"""对接 AstrBot 收发事件与 A_memorix 的人物事实及增量摘要窗口。"""

from collections import OrderedDict
from contextlib import closing
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Set, Tuple
import asyncio
import hashlib
import json
import sqlite3
import time

from ...astrbot_compat.adapters.memory_model import LLMServiceClient
from ..A_memorix.core.image.component_paths import build_chat_external_ref
from ..A_memorix.core.utils.summary_identity import observe_identity
from ..chat.message_receive.message import GroupInfo, MessageInfo, SessionMessage, UserInfo
from ..common.async_work import run_sync_work
from ..common.data_models.message_component_data_model import MessageSequence
from ..common.llm_json import parse_llm_json
from ..common.logger import get_logger
from ..config.config import global_config
from . import sharing_group_service
from .image_writeback_journal import ImageWritebackJournal
from .memory_service import MemoryService
from .person_fact_reverification import reclassify_historical_person_facts
from .person_fact_verifier import verify_direct_person_fact

logger = get_logger("memory_flow_service")


@dataclass
class PersonFactEvidence:
    target_messages: List[SessionMessage]
    context_messages: List[SessionMessage]


class PersonFactWritebackService:
    """只以本轮交棒批次中的真实消息为证据，不从回复或渲染后的历史反推原话。"""

    def __init__(self, service: MemoryService) -> None:
        self.service = service
        self._queue: asyncio.Queue[Tuple[str, str, str, PersonFactEvidence]] = asyncio.Queue(maxsize=256)
        self._worker_task: Optional[asyncio.Task] = None
        self._stopping = False
        self._path = service.plugin.data_dir / "a-memorix" / "pending.sqlite3"
        self._reverify_task: Optional[asyncio.Task] = None
        self._extractor = LLMServiceClient(task_name="utils", request_type="A_Memorix.person_fact_writeback")
        # 仅复用成功提取的证据窗口；限制容量，避免长期保存所有聊天证据。
        self._extraction_cache: OrderedDict[str, List[Dict[str, str]]] = OrderedDict()

    async def start(self) -> None:
        if self._worker_task is not None and not self._worker_task.done():
            return
        self._stopping = False
        self._worker_task = asyncio.create_task(self._worker_loop(), name="A_Memorix.person_fact_writeback")
        self._reverify_task = asyncio.create_task(self._historical_reclassify_loop(), name="person_fact_reverification")

    async def _historical_reclassify_loop(self) -> None:
        """后台分批恢复旧自动提取事实的分类，持久化游标以支持重启续跑。"""

        state_path = self._path.parent / "person_fact_classification_cursor.json"
        await asyncio.sleep(5)
        while not self._stopping:
            try:
                if not global_config.a_memorix.integration.person_fact_writeback_enabled:
                    await asyncio.sleep(30)
                    continue
                if await run_sync_work(state_path.exists):
                    state = json.loads(await run_sync_work(state_path.read_text, encoding="utf-8"))
                else:
                    state = {}
                if not isinstance(state, dict):
                    raise ValueError("历史人物事实分类进度文件格式错误")
                cursor = str(state.get("cursor", "") or "")
                result = await reclassify_historical_person_facts(self.service, cursor=cursor, limit=50)
                next_cursor = str(result["next_cursor"]) if result["has_more"] else ""
                temporary_path = state_path.with_suffix(".json.tmp")
                progress = {
                    "cursor": next_cursor,
                    "processed_total": int(state.get("processed_total", 0)) + int(result["processed"]),
                    "promoted_total": int(state.get("promoted_total", 0)) + int(result["promoted"]),
                    "updated_at": time.time(),
                }
                await run_sync_work(temporary_path.write_text, json.dumps(progress, ensure_ascii=False), encoding="utf-8")
                await run_sync_work(temporary_path.replace, state_path)
                if int(result["promoted"]):
                    logger.info(f"历史人物事实分类完成一批：晋升 {result['promoted']} 条")
                if result["has_more"]:
                    await asyncio.sleep(1)
                else:
                    await asyncio.sleep(24 * 3600)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.error(f"历史人物事实分类失败: {exc}", exc_info=True)
                await asyncio.sleep(60)

    def evidence_window(
        self, session_id: str, message_id: str, message: Optional[SessionMessage] = None, text: str = "",
    ) -> List[SessionMessage]:
        """仅保留会话内最近八条授权发言，重复投递不能改变原始证据。"""
        with closing(sqlite3.connect(self._path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("""CREATE TABLE IF NOT EXISTS person_fact_messages (
                session_id TEXT, message_id TEXT, sender_id TEXT, sender_name TEXT, body TEXT,
                platform TEXT NOT NULL DEFAULT '', PRIMARY KEY(session_id, message_id))""")
            if not any(column[1] == "platform" for column in db.execute("PRAGMA table_info(person_fact_messages)")):
                db.execute("ALTER TABLE person_fact_messages ADD COLUMN platform TEXT NOT NULL DEFAULT ''")
            if message is not None:
                db.execute("""INSERT OR IGNORE INTO person_fact_messages
                    (session_id, message_id, sender_id, sender_name, body, platform) VALUES (?,?,?,?,?,?)""",
                           (session_id, message_id, message.sender_id, message.sender_name, text, message.platform))
                db.execute("""DELETE FROM person_fact_messages WHERE session_id=? AND rowid NOT IN (
                    SELECT rowid FROM person_fact_messages WHERE session_id=? ORDER BY rowid DESC LIMIT 8)""",
                           (session_id, session_id))
                return []
            rows = db.execute("""SELECT message_id,sender_id,sender_name,body,platform FROM person_fact_messages
                WHERE session_id=? AND rowid <= (SELECT rowid FROM person_fact_messages
                WHERE session_id=? AND message_id=?) ORDER BY rowid""", (session_id, session_id, message_id))
            return [SessionMessage(platform=platform, session_id=session_id, message_id=mid, processed_plain_text=body,
                                   message_info=MessageInfo(UserInfo(uid, name)))
                    for mid, uid, name, body, platform in rows
                    if self.service.plugin.memory_scope.allowed(session_id, uid)]

    async def shutdown(self) -> None:
        self._stopping = True
        if self._reverify_task is not None:
            self._reverify_task.cancel()
            try:
                await self._reverify_task
            except asyncio.CancelledError:
                pass
            self._reverify_task = None
        worker = self._worker_task
        self._worker_task = None
        if worker is not None:
            worker.cancel()
            try:
                await worker
            except asyncio.CancelledError:
                pass
        while not self._queue.empty():
            self._queue.get_nowait()
            self._queue.task_done()
        self._extraction_cache.clear()

    async def enqueue(
        self, *, session_id: str, group_id: str, reply_text: str, batch: List[Dict[str, Any]], reply_to: str,
    ) -> None:
        if (
            self._stopping
            or not global_config.a_memorix.plugin.enabled
            or not global_config.memory_tuning.write_on_message
            or not global_config.a_memorix.integration.person_fact_writeback_enabled
        ):
            return
        if self._looks_ephemeral(reply_text):
            return
        if sum(item["message_id"] == reply_to for item in batch) != 1:
            return
        target = next(item for item in batch if item["message_id"] == reply_to)
        if not target.get("_fact_text") or not self.service.plugin.memory_scope.allowed(session_id, target["sender_id"]):
            return
        messages = await run_sync_work(self.evidence_window, session_id, reply_to)
        if not messages or messages[-1].message_id != reply_to or messages[-1].sender_id != target["sender_id"]:
            return
        if messages[-1].processed_plain_text != target["_fact_text"]:
            return
        evidence = PersonFactEvidence(
            target_messages=[m for m in reversed(messages) if m.sender_id == target["sender_id"]][:3],
            context_messages=messages,
        )
        try:
            self._queue.put_nowait((session_id, group_id, reply_text, evidence))
        except asyncio.QueueFull:
            logger.warning("人物事实写回队列已满，跳过本次回复")

    async def _worker_loop(self) -> None:
        while not self._stopping:
            message = await self._queue.get()
            try:
                await self._handle_message(*message)
            except Exception as exc:
                logger.warning(f"人物事实写回处理失败: {exc}", exc_info=True)
            finally:
                self._queue.task_done()

    async def _handle_message(
        self, session_id: str, group_id: str, reply_text: str, evidence: PersonFactEvidence,
    ) -> None:
        target = evidence.target_messages[0]
        if not all(
            self.service.plugin.memory_scope.allowed(session_id, item.sender_id)
            for item in [target, *evidence.context_messages]
        ):
            return
        user_evidence_text = self._format_user_evidence(evidence)
        async with self.service.use_kernel() as kernel:
            identity = await run_sync_work(
                observe_identity, kernel.metadata_store, platform=session_id, user_id=target.sender_id,
                aliases=[target.sender_name], group_id=group_id, message_platform=target.platform,
            )
        person_id = identity["person_id"]
        person_name = identity["canonical_name"]

        # 事实值只来自用户证据；分段回复不应反复提取同一窗口。
        # 上下文正文或人物身份变化会改变键，调用失败则不写入缓存。
        cache_key = hashlib.sha256(json.dumps(
            [session_id, person_id, user_evidence_text], ensure_ascii=False,
        ).encode("utf-8")).hexdigest()
        if cache_key in self._extraction_cache:
            facts = self._extraction_cache[cache_key]
            self._extraction_cache.move_to_end(cache_key)
        else:
            facts = await self._extract_facts(person_name, reply_text, user_evidence_text)
            self._extraction_cache[cache_key] = facts
            while len(self._extraction_cache) > 256:
                self._extraction_cache.popitem(last=False)
        if not facts:
            return

        by_id = {message.message_id: message for message in evidence.target_messages}
        for item in facts:
            fact = item["fact"]
            source = by_id.get(item["evidence_message_id"])
            if source is None or not verify_direct_person_fact(
                message=source, fact=fact, evidence_message_id=item["evidence_message_id"],
                evidence_quote=item["evidence_quote"], person_id=person_id, person_name=person_name,
                session_id=session_id,
            ):
                continue
            payload_fingerprint = hashlib.md5(f"{person_id}|{session_id}|{fact}".encode()).hexdigest()
            result = await self.service.ingest_text(
                external_id=f"person_fact:{person_id}:{payload_fingerprint}", source_type="person_fact",
                text=fact, chat_id=session_id, person_ids=[person_id], participants=[person_name], tags=["person_fact"],
                metadata={
                    "platform": source.platform, "session_id": session_id,
                    "person_id": person_id, "person_name": person_name,
                    "writeback_source": "memory_flow_service", "evidence_source": "user_supported",
                    "evidence_message_ids": [source.message_id],
                    "fact_claim": {"authority": "direct_user", "stability": "stable", "profile_section": "stable_facts"},
                },
                respect_filter=True, user_id=target.sender_id, group_id=group_id,
            )
            if not result.success:
                raise RuntimeError(result.detail)

    @staticmethod
    def _format_evidence_message_line(item: SessionMessage, *, include_sender: bool) -> str:
        text = item.processed_plain_text.strip()
        if not text:
            return ""
        if not include_sender:
            return text
        sender_name = item.sender_name or item.sender_id
        return f"{sender_name}: {text}"

    @staticmethod
    def _format_user_evidence(evidence: PersonFactEvidence) -> str:
        target_lines: List[str] = []
        for item in evidence.target_messages[:3]:
            line = PersonFactWritebackService._format_evidence_message_line(item, include_sender=False)
            if line:
                message_id = str(item.message_id or "").strip()
                target_lines.append(f"- [消息ID: {message_id}] {line}" if message_id else f"- {line}")

        context_lines: List[str] = []
        target_references = {
            str(item.message_id or "").strip() or id(item): str(item.message_id or "").strip() or f"第{index}条"
            for index, item in enumerate(evidence.target_messages[:3], start=1)
        }
        for item in evidence.context_messages[:8]:
            reference = target_references.get(str(item.message_id or "").strip() or id(item))
            # 保留对话顺序与短答的位置，但不再次发送目标用户的证据正文。
            line = (f"[目标用户发言，正文见目标证据 {reference}]" if reference is not None else
                    PersonFactWritebackService._format_evidence_message_line(item, include_sender=True))
            if line:
                context_lines.append(f"- {line}")

        parts: List[str] = []
        if target_lines:
            parts.append("目标用户原始发言（事实值必须来自这里）：\n" + "\n".join(target_lines))
        if context_lines:
            parts.append(
                "邻近上下文（只用于理解省略、追问和指代，不能单独作为事实来源）：\n" + "\n".join(context_lines)
            )
        return "\n\n".join(parts)

    async def _extract_facts(self, person_name: str, reply_text: str, user_evidence_text: str) -> List[Dict[str, str]]:
        prompt = f"""你要从用户原始发言中提取“关于{person_name}的稳定事实”。

目标人物：{person_name}
用户原始发言证据：
{user_evidence_text}

机器人回复：
{reply_text}

请只提取满足以下条件的事实：
1. 事实值必须能被“目标用户原始发言”直接支持，不能只来自机器人回复或邻近上下文。
2. 明确是关于目标人物本人的信息。
3. 具有相对稳定性，可以作为长期记忆保存。
4. 用简洁中文陈述句表达。
5. 只接受以“我/我的/本人/自己”开头的完整自述。引文必须保留主语，事实只把主语改成目标人物的名字，其他文字逐字保留。
6. 邻近上下文只用于排除转述和玩笑，不补全省略主语的短答。

不要提取：
- 机器人的情绪、计划、临时动作、客套话
- 仅由机器人提出的建议、猜测、玩笑、回忆或承诺
- 只适用于当前时刻的短期安排
- 不确定、猜测、反问
- 与目标人物无关的信息

严格输出 JSON 数组，每项包含 fact、evidence_message_id、evidence_quote。证据片段必须逐字摘自目标用户原始发言。请勿编造消息 ID。例：
[{{"fact":"他喜欢打游戏","evidence_message_id":"消息ID","evidence_quote":"我喜欢打游戏"}}]
如果没有可写入的事实，输出 []"""
        try:
            response_result = await self._extractor.generate_response(prompt)
        except Exception as exc:
            raise RuntimeError("人物事实提取模型调用失败") from exc
        return self._parse_fact_items(response_result.response)

    @staticmethod
    def _parse_fact_items(raw: str) -> List[Dict[str, str]]:
        """仅保留带有消息 ID 和原话的结构化候选。"""

        text = str(raw or "").strip()
        if not text:
            raise ValueError("人物事实提取响应为空")
        try:
            payload = parse_llm_json(text, repair=True)
        except Exception as exc:
            raise ValueError("人物事实提取响应不是有效 JSON") from exc
        if not isinstance(payload, list):
            raise ValueError("人物事实提取响应必须为数组")
        items: List[Dict[str, str]] = []
        fields = ("fact", "evidence_message_id", "evidence_quote")
        for raw_item in payload:
            if not isinstance(raw_item, dict) or not all(isinstance(raw_item.get(key), str) for key in fields):
                continue
            item = {key: raw_item[key].strip() for key in fields}
            if len(item["fact"]) >= 4 and item not in items:
                items.append(item)
        return items[:5]

    @staticmethod
    def _looks_ephemeral(text: str) -> bool:
        content = str(text or "").strip()
        if not content:
            return True
        ephemeral_markers = (
            "哈哈",
            "好的",
            "收到",
            "嗯嗯",
            "晚安",
            "早安",
            "拜拜",
            "谢谢",
            "在吗",
            "？",
        )
        if len(content) <= 8 and any(marker in content for marker in ephemeral_markers):
            return True
        return False


@dataclass
class ChatSummaryWritebackState:
    last_trigger_message_count: int = 0
    last_trigger_time: float = 0.0


class ChatSummaryWritebackService:
    def __init__(self, service: MemoryService) -> None:
        self.service = service
        self.fact_writeback = PersonFactWritebackService(service)
        self.windows: Dict[str, List[SessionMessage]] = {}
        self._queue: asyncio.Queue[str] = asyncio.Queue()
        self._queued: Set[str] = set()
        self._worker_task: Optional[asyncio.Task] = None
        self._stopping = False
        self._states: Dict[str, ChatSummaryWritebackState] = {}
        self._path = service.plugin.data_dir / "a-memorix" / "pending.sqlite3"
        self._lock = asyncio.Lock()

    async def start(self) -> None:
        if not global_config.a_memorix.plugin.enabled:
            await self.shutdown()
            await self.service.shutdown(permanent=False)
            return
        await run_sync_work(sharing_group_service.initialize, self.service.plugin.memory_config)
        await self.service.get_kernel()
        scope = self.service.plugin.memory_scope
        scope.session_ids.update(await self.service.chat_ids())
        if not global_config.memory_tuning.write_on_message:
            await self.shutdown()
            return
        async with self._lock:
            if global_config.a_memorix.integration.person_fact_writeback_enabled:
                await self.fact_writeback.start()
            else:
                await self.fact_writeback.shutdown()
            self._stopping = False
            if self._worker_task is None or self._worker_task.done():
                self._worker_task = asyncio.create_task(self._worker_loop(), name="memory_chat_summary_writeback")
            for session_id in await run_sync_work(self._pending_sessions):
                if session_id not in self._queued:
                    self._queued.add(session_id)
                    self._queue.put_nowait(session_id)

    async def shutdown(self) -> None:
        async with self._lock:
            self._stopping = True
            await self.fact_writeback.shutdown()
            worker = self._worker_task
            self._worker_task = None
            if worker is not None:
                worker.cancel()
                try:
                    await worker
                except asyncio.CancelledError:
                    pass
            self._queued.clear()
            self._states.clear()
            while not self._queue.empty():
                self._queue.get_nowait()
                self._queue.task_done()

    async def enqueue(self, message: SessionMessage) -> None:
        if self._stopping or not global_config.a_memorix.plugin.enabled:
            return
        if not global_config.memory_tuning.write_on_message or not message.sender_id:
            return
        if not self.service.plugin.memory_scope.allowed(message.session_id, message.sender_id):
            return
        if self._worker_task is None or self._worker_task.done():
            await self.start()
        async with self._lock:
            if self._stopping:
                return
            for session_id in await run_sync_work(self._pending_sessions, message):
                if session_id not in self._queued:
                    self._queued.add(session_id)
                    self._queue.put_nowait(session_id)

    async def _worker_loop(self) -> None:
        while not self._stopping:
            session_id = await self._queue.get()
            self._queued.remove(session_id)
            try:
                await self._handle_message(session_id)
            except Exception as exc:
                logger.warning(f"聊天摘要写回处理失败: {exc}", exc_info=True)
            finally:
                self._queue.task_done()

    def _pending_sessions(self, message: Optional[SessionMessage] = None) -> List[str]:
        """消息先提交到 SQLite，队列只传递可重复生成的会话通知。"""
        threshold = max(1, global_config.memory_tuning.episode_min_messages)
        with closing(sqlite3.connect(self._path)) as conn, conn:
            if message is None:
                conn.execute("""CREATE TABLE IF NOT EXISTS pending (
                    seq INTEGER PRIMARY KEY, session TEXT NOT NULL, message_id TEXT NOT NULL,
                    payload TEXT NOT NULL, UNIQUE(session, message_id))""")
                rows = conn.execute("""SELECT session FROM pending GROUP BY session
                    HAVING COUNT(*) >= ? ORDER BY MIN(seq)""", (threshold,))
                return [row[0] for row in rows]
            session_id = message.session_id
            payload = {
                "platform": message.platform,
                "message_id": message.message_id, "sender": asdict(message.message_info.user_info),
                "processed_plain_text": message.processed_plain_text, "received_at": message.received_at,
                "is_bot": message.is_bot, "reply_to": message.reply_to, "image_paths": message.image_paths,
                "bot_user_id": message.bot_user_id,
                # 引用与转发必须在触发摘要时仍然可见，不能只留渲染后的正文。
                "components": message.raw_message.to_dict(),
                "group": asdict(message.message_info.group_info) if message.message_info.group_info else None,
            }
            conn.execute("INSERT INTO pending(session, message_id, payload) VALUES (?, ?, ?) "
                         "ON CONFLICT(session,message_id) DO NOTHING",
                         (session_id, message.message_id, json.dumps(payload, ensure_ascii=False)))
            ready = conn.execute("SELECT 1 FROM pending WHERE session=? LIMIT 1 OFFSET ?",
                                 (session_id, threshold - 1)).fetchone()
            return [session_id] if ready else []

    def _pending_window(self, session_id: str, threshold: int, *, consumed: int = 0) -> List[SessionMessage]:
        """从摘要窗口恢复消息与引用层级，不保存图片字节和宿主事件。"""
        with closing(sqlite3.connect(self._path)) as conn, conn:
            if consumed:
                conn.execute("""DELETE FROM pending WHERE seq IN (
                    SELECT seq FROM pending WHERE session=? ORDER BY seq LIMIT ?)""", (session_id, consumed))
            rows = conn.execute("SELECT payload FROM pending WHERE session=? ORDER BY seq LIMIT ?",
                                (session_id, threshold)).fetchall()
        messages = []
        for row in rows:
            item = json.loads(row[0])
            group = item.pop("group", None)
            info = MessageInfo(user_info=UserInfo(**item.pop("sender")), group_info=GroupInfo(**group) if group else None)
            components = MessageSequence.from_dict(item.pop("components", []))
            messages.append(SessionMessage(
                platform=item.pop("platform", session_id.partition(":")[0]), session_id=session_id, message_info=info,
                raw_message=components, **item,
            ))
        return messages

    async def _handle_message(self, session_id: str) -> None:
        threshold = max(1, global_config.memory_tuning.episode_min_messages)
        window = await run_sync_work(self._pending_window, session_id, threshold)
        if len(window) < threshold:
            return
        state = self._states.get(session_id)
        if state is None:
            async with self.service.use_kernel() as kernel:
                restored_count = await run_sync_work(kernel.metadata_store.get_summary_checkpoint_count, session_id)
            state = ChatSummaryWritebackState(last_trigger_message_count=restored_count)
            self._states[session_id] = state
        while len(window) >= threshold:
            if not global_config.a_memorix.plugin.enabled or not global_config.memory_tuning.write_on_message:
                return
            if not all(self.service.plugin.memory_scope.allowed(session_id, item.sender_id) for item in window):
                return
            self.windows[session_id] = window
            message_time = max(item.received_at for item in window)
            pending_message_count = len(window)
            total_message_count = state.last_trigger_message_count + pending_message_count
            configured_context_length = threshold
            context_length = min(configured_context_length, pending_message_count)
            try:
                result = await self.service.ingest_summary(
                    external_id=f"chat_auto_summary:{session_id}:{window[0].message_id}:{window[-1].message_id}",
                    chat_id=session_id,
                    text="",
                    participants=[],
                    time_end=message_time,
                    metadata={
                        "generate_from_chat": True,
                        "context_length": context_length,
                        "configured_context_length": configured_context_length,
                        "writeback_source": "memory_flow_service",
                        "trigger": "message_threshold",
                        "previous_trigger_message_count": state.last_trigger_message_count,
                        "pending_message_count": pending_message_count,
                        "trigger_message_count": total_message_count,
                        "summary_review_count": 2,
                    },
                    respect_filter=True,
                    user_id=window[-1].sender_id,
                )
                if not result.success:
                    logger.warning(
                        f"聊天摘要自动写回失败: session_id={session_id} detail={result.detail}",
                    )
                    return
            finally:
                self.windows.pop(session_id, None)
            # 检查点与待处理窗口分库提交，重启重放已经完成的窗口不能重复计数。
            async with self.service.use_kernel() as kernel:
                total_message_count = await run_sync_work(kernel.metadata_store.get_summary_checkpoint_count, session_id)
            window = await run_sync_work(self._pending_window, session_id, threshold, consumed=len(window))
            state.last_trigger_message_count = total_message_count
            state.last_trigger_time = time.time()
            logger.info(
                f"聊天摘要自动写回成功: session_id={session_id} trigger=message_threshold "
                f"total_messages={total_message_count} context_length={context_length} "
                f"detail={result.detail}",
            )


class ImageMemoryWritebackService:
    """按消息持久化原图，按稳定的组件路径写入 A_memorix。"""

    def __init__(self, service: MemoryService) -> None:
        self.service = service
        self._journal_path = service.plugin.data_dir / "image_writeback.sqlite3"
        self._journal: Optional[ImageWritebackJournal] = None
        self._worker_task: Optional[asyncio.Task] = None
        self._lock = asyncio.Lock()
        self._wakeup = asyncio.Event()

    async def start(self) -> None:
        if not self.service.plugin.image_memory_enabled:
            await self.shutdown()
            return
        async with self._lock:
            if self._worker_task is not None and not self._worker_task.done():
                return
            self._journal = await run_sync_work(ImageWritebackJournal, self._journal_path)
            self._worker_task = asyncio.create_task(self._worker_loop(), name="A_Memorix.image_writeback")

    async def shutdown(self) -> None:
        async with self._lock:
            worker = self._worker_task
            if worker is not None:
                worker.cancel()
                try:
                    await worker
                except asyncio.CancelledError:
                    pass
            self._worker_task = None
            self._journal = None

    async def enqueue(
        self, session_id: str, message_id: str, sender_id: str, occurred_at: Optional[float],
        user_statement: str, components: Dict[str, bytes],
    ) -> None:
        if not self.service.plugin.image_memory_enabled:
            return
        await self.start()
        await run_sync_work(
            self._journal.enqueue, session_id, message_id, sender_id, occurred_at, user_statement, components,
        )
        self._wakeup.set()

    def list_jobs(self, status: str = "", limit: int = 25, offset: int = 0) -> Dict[str, Any]:
        # 管理服务独立读取任务，不启动消息接收或模型调用。
        journal = ImageWritebackJournal(self._journal_path)
        return journal.list_jobs(status, limit, offset)

    async def _worker_loop(self) -> None:
        journal = self._journal
        plugin = self.service.plugin
        while True:
            self._wakeup.clear()
            job = await run_sync_work(journal.next_job) if plugin.image_memory_enabled else None
            if job is None:
                try:
                    await asyncio.wait_for(self._wakeup.wait(), timeout=2.0)
                except TimeoutError:
                    pass
                continue
            chat_id, message_id = job["session_id"], job["message_id"]
            try:
                if not job["components"]:
                    raise ValueError("图片入库任务的来源组件不存在")
                if plugin.memory_scope.allowed(chat_id, job["components"][0]["sender_id"]):
                    await self._handle_message(job)
                await run_sync_work(journal.complete, chat_id, message_id)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                max_retries = self.service._config["image_memory"]["job_max_retries"]
                await run_sync_work(journal.fail, job, str(exc), 1 + max_retries)
                logger.warning(f"图片记忆写入失败，任务已保留: {chat_id} / {message_id}: {exc}", exc_info=True)

    async def _handle_message(self, job: Dict[str, Any]) -> None:
        chat_id, message_id = job["session_id"], job["message_id"]
        failures: List[Exception] = []
        for component in job["components"]:
            component_path = component["component_path"]
            try:
                result = await self.service.image_memory(
                    action="ingest",
                    image_bytes=component["image_bytes"],
                    source_kind="chat",
                    external_ref=build_chat_external_ref(
                        chat_id=chat_id, message_id=message_id, component_path=component_path,
                    ),
                    scope_type="chat",
                    chat_id=chat_id,
                    message_id=message_id,
                    component_path=component_path,
                    occurred_at=component["occurred_at"],
                    user_statement=component["user_statement"],
                )
                if not result.get("success"):
                    raise RuntimeError(str(result.get("error") or "图片记忆写入失败"))
                content_hash = result["content_hash"]
                description = await run_sync_work(self.service.plugin.image_manager.get_cached_image_description, content_hash)
                if description:
                    await self.service.plugin._sync_image_description(content_hash, f"[图片：{description}]")
            except Exception as exc:
                exc.add_note(f"图片组件处理失败: message_id={message_id}, component_path={component_path}")
                failures.append(exc)
        if failures:
            # 逐张处理后整批重试。已成功的组件通过 external_ref 去重。
            raise ExceptionGroup("; ".join(str(error) for error in failures), failures)
