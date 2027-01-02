"""conversation 数据表读写。

宿主与插件共享版本化的 history，插件的读改写必须基于同一版本，
因此对话数据表的写入全部收口在本模块，其他模块不直接接触
conversation_manager 的写接口。
"""

from astrbot.api import logger
from astrbot.api.event import AstrMessageEvent
from astrbot.core.agent.message import Message, dump_messages
from astrbot.core.conversation_mgr import ConversationConflictError
from astrbot.core.provider.entities import ProviderRequest
from astrbot.core.utils.image_input import prepare_request_images
from astrbot.core.utils.media_utils import IMAGE_COMPRESS_DEFAULT_MAX_SIZE
from astrbot.core.utils.session_lock import session_lock_manager
from typing import Callable, List, Optional
import json

from ..event.message_adapter import image_refs_of

MESSAGE_ID_PREFIX = "消息id："
"""消息id 块的固定前缀。

写入侧（`core/entries.py` 的 `prepare_entry()`）与定位侧（`fill_content()`）
共用，不要在两处各写一份 `"消息id："` 字面量，否则改前缀时必然漏一处。
"""

QUOTED_MESSAGE_HEAD = "<Quoted Message>\n"
QUOTED_MESSAGE_TAIL = "\n</Quoted Message>"
"""引用块的标签，与核心 `agent_media.append_quoted_content()` 生成的完全一致。

核心用它包住被引用消息的正文，插件在块内补 `MESSAGE_ID_PREFIX` 标出被引用的
是哪一条（`core/entries.py::_append_quote_message()`）。这里沿用同一对标签，
bot 自身的发言被引用时也走同样的形态。
"""

CONTEXT_SUMMARY_MARKER = "【上下文状态摘要-内部参考】\n"
"""持久化摘要消息的内部标记。"""


class HistoryChanged(ConversationConflictError):
    """会话已切换或摘要依据的原文已改变，不能再提交旧快照。"""


def _decode(history) -> list:
    if isinstance(history, str):
        try:
            return json.loads(history)
        except json.JSONDecodeError as e:
            logger.warning(f"[MaiBot] 解析 conversation 历史失败: {e}")
            return []
    return history or []


async def _open(conv_mgr, session_id: str, snapshot: Optional[dict] = None):
    """取出会话 ID 与历史，任一步失败返回 (None, None)。"""
    try:
        conversation_id = await conv_mgr.get_curr_conversation_id(session_id)
        if not conversation_id:
            return None, None
        conversation = await conv_mgr.get_conversation(session_id, conversation_id)
        if not conversation:
            return None, None
        if snapshot is not None:
            snapshot["cid"] = conversation_id
            snapshot["revision"] = conversation.revision
        return conversation_id, _decode(conversation.history)
    except Exception as e:
        logger.warning(f"[MaiBot] 读取 conversation 失败: {e}")
        return None, None


PERSIST_CONFLICT_ATTEMPTS = 3
"""会话锁外的其他写入造成版本冲突时，最多尝试的次数。"""


async def _mutate(
    conv_mgr, session_id: str, mutate: Callable[[List[dict]], bool], *,
    expected_cid: str = "", saved: Optional[dict] = None,
) -> bool:
    """读历史、就地施加改动、整段写回;遇版本冲突重读重试。

    主会话在准备请求前就读取 revision，直到 `_finish_turn()` 返回才释放会话锁。
    与它共用同一把锁，并且在锁内读取历史，避免用等待前的旧快照覆盖回复。
    会话管理操作仍可能修改版本；冲突时重新读取并应用改动。

    `mutate(history)` 返回 False 表示这次无需写入(例如目标消息不存在)。
    """
    async with session_lock_manager.acquire_lock(session_id):
        for attempt in range(1, PERSIST_CONFLICT_ATTEMPTS + 1):
            current = {}
            conversation_id, history = await _open(conv_mgr, session_id, current)
            if expected_cid and conversation_id != expected_cid:
                raise HistoryChanged("会话已切换，取消旧会话写入")
            if conversation_id is None:
                return False
            history = text_history(history)
            if not mutate(history):
                return False
            try:
                if revision := current.get("revision"):
                    await conv_mgr.db.conversation_store.append(
                        conversation_id, [], history=history, origin="plugin",
                        expected_head=revision.head_seq, expected_leaf=revision.leaf_event_id,
                    )
                else:
                    await conv_mgr.update_conversation(session_id, conversation_id, history=history)
                if saved is not None:
                    saved.update(current)
                return True
            except ConversationConflictError:
                if attempt >= PERSIST_CONFLICT_ATTEMPTS:
                    if expected_cid:
                        raise
                    logger.warning(
                        f"[MaiBot] conversation 连续 {attempt} 次版本冲突,放弃本次写入:"
                        f" session={session_id}"
                    )
                    return False
            except Exception as e:
                if expected_cid:
                    raise
                logger.warning(f"[MaiBot] 写入 conversation 失败: {e}")
                return False
    return False


async def mark_sent_reply_quote(
    conv_mgr, session_id: str, quote_target_id: str, quoted_text: str
) -> bool:
    """给本会话最后一条 bot 发言补一个引用块，标出它引用了哪条消息。

    对齐上游 `append_sent_message_to_chat_history(..., source_kind="guided_reply")`：
    上游把这条发言的 `raw_message`（含 `Reply` 组件）留在 `_chat_history` 里，
    `_find_recent_reply_to_target()` 反查时靠组件取引用目标。AstrBot 的 bot 发言
    由核心落库成纯文本、组件不进历史，因此改用核心自己的 `<Quoted Message>` 标签
    形态，块内用 `MESSAGE_ID_PREFIX` 标出被引用消息，与 user 消息的引用块一致。

    不新增 assistant 条目：核心已经写过这条发言，再追加一条会让同一段话在历史里
    出现两次，模型会当成自己说了两遍。

    `_mutate()` 等核心提交本轮发言后再读取历史，避免标到上一条上。
    """

    def mark(history: list) -> bool:
        for entry in reversed(history):
            if not isinstance(entry, dict) or entry.get("role") != "assistant":
                continue
            content = entry.get("content")
            blocks = (
                content
                if isinstance(content, list)
                else [{"type": "text", "text": str(content or "")}]
            )
            if quoted_target_of(entry):
                return False
            entry["content"] = [
                *blocks,
                {
                    "type": "text",
                    "text": (
                        f"{QUOTED_MESSAGE_HEAD}{quoted_text}\n\n"
                        f"{MESSAGE_ID_PREFIX}{quote_target_id}{QUOTED_MESSAGE_TAIL}"
                    ),
                },
            ]
            return True
        return False

    return await _mutate(conv_mgr, session_id, mark)


async def append_sent_image_blocks(conv_mgr, session_id: str, blocks: list) -> bool:
    """给本会话最后一条 bot 发言补图片描述块。

    对齐上游 `append_sent_message_to_chat_history()`：上游把带 `ImageComponent`
    的 `raw_message` 留在历史里，planner 读到的是组件的 `[图片：描述]`；核心只把
    这条发言落库成纯文本，图片位整个消失，planner 因此永远看不见 bot 自己发过图。
    这里等核心提交后补一条与 user 消息同形态的 `[图片]` 与 `<image_content>`
    块（`MESSAGE_FORMAT_SECTION` 描述的就是这个形态）。

    不新增 assistant 条目：核心已经写过这条发言，再追加一条会让同一段话在历史里
    出现两次。已有自身图片或描述时跳过，引用块里的描述属于被引用的消息。

    `blocks` 由调用方按图片顺序拼好，本函数只负责落库位置。
    """

    def append(history: list) -> bool:
        for entry in reversed(history):
            if not isinstance(entry, dict) or entry.get("role") != "assistant":
                continue
            content = entry.get("content")
            existing = (
                content
                if isinstance(content, list)
                else [{"type": "text", "text": str(content or "")}]
            )
            for block in existing:
                if not isinstance(block, dict):
                    continue
                if block.get("type") == "image_url":
                    return False
                if block.get("type") == "text":
                    text = block["text"]
                    if not text.startswith(QUOTED_MESSAGE_HEAD) and "<image_content>" in text:
                        return False
            entry["content"] = [*existing, *blocks]
            return True
        return False

    return await _mutate(conv_mgr, session_id, append)


def _item_text(item: dict) -> str:
    """把一条历史的消息正文拉平成文本（块列表拼成一行）。"""
    content = item.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            str(part.get("text") or "")
            for part in content
            if isinstance(part, dict) and part.get("type") == "text"
        )
    return ""


def _anchor_of(item: dict) -> str:
    """取一条历史的 `消息id：` 标记值，作为这条消息的稳定身份。

    插件写入的 user 消息尾部都带这个块（`entries.prepare_entry()` 生成）；没有
    的（assistant / tool）返回空串，锚点只落在带 id 的那类消息上。
    """
    if item.get("role") != "user":
        return ""
    content = item.get("content")
    if isinstance(content, list) and content:
        marker = content[-1]
        if marker.get("type") != "text":
            return ""
        text = marker["text"]
    elif isinstance(content, str):
        text = content.rpartition("\n")[2]
    else:
        return ""
    if text.startswith(MESSAGE_ID_PREFIX) and "\n" not in text:
        return text[len(MESSAGE_ID_PREFIX) :].strip()
    return ""


def quoted_target_of(entry: dict) -> str:
    """从一条历史发言的引用块里取被引用消息 id，没有则返回空串。"""
    content = entry.get("content")
    blocks = (
        content
        if isinstance(content, list)
        else [{"type": "text", "text": str(content or "")}]
    )
    for block in blocks:
        if not isinstance(block, dict):
            continue
        text = str(block.get("text") or "")
        if not text.startswith(QUOTED_MESSAGE_HEAD):
            continue
        for line in reversed(text.splitlines()):
            if line.startswith(MESSAGE_ID_PREFIX):
                return line[len(MESSAGE_ID_PREFIX) :].strip()
    return ""


def text_history(messages: List[dict]) -> List[dict]:
    """仅替换会话中的图像块，不改原始事件、图片库和本轮模型输入。"""
    result = []
    for item in messages:
        content = item.get("content")
        if not isinstance(content, list) or not any(part.get("type") == "image_url" for part in content):
            result.append(item)
            continue
        blocks = [part for part in content if part.get("type") != "image_url"]
        text = "\n".join(part["text"] for part in blocks if part.get("type") == "text")
        if "[图片]" not in text and "<image_content>" not in text:
            blocks.insert(0, {"type": "text", "text": "[图片]"})
        result.append({**item, "content": blocks})
    return result


async def load_history(conv_mgr, session_id: str, *, snapshot: Optional[dict] = None) -> list:
    """读取会话历史，失败时返回空列表。"""
    _, history = await _open(conv_mgr, session_id, snapshot)
    if not history:
        return []
    cleaned = text_history(history)
    if snapshot is not None and cleaned != history:
        snapshot["images_removed"] = True
    return cleaned


def context_summary_text(item: dict) -> str | None:
    """读取插件持久化的上下文摘要，普通聊天消息返回 None。"""
    if not isinstance(item, dict) or item.get("role") != "user":
        return None
    content = item.get("content") or ""
    if isinstance(content, list):
        if len(content) != 1 or not isinstance(content[0], dict) or content[0].get("type") != "text":
            return None
        content = content[0].get("text")
    if isinstance(content, str) and content.startswith(CONTEXT_SUMMARY_MARKER):
        return content[len(CONTEXT_SUMMARY_MARKER) :]
    return None


async def save_entries(conv_mgr, session_id: str, entries: List[dict]) -> Optional[str]:
    """把一批 entry 追加进历史，只读一次、写一次。

    `history` 是整段覆盖写：核心侧每次调用都会在写锁内重建完整
    快照再比对全量 history。逐条 entry 写入会让一次批量落库变成 N 次全量
    快照重建，历史越长单次事务越久，写锁占用随之线性放大，最终把并发的
    metrics/会话写入挤到 `database is locked`。因此这里合并成一次读改写。
    """
    blocks_list = [entry["blocks"] for entry in entries if entry.get("blocks")]
    if not blocks_list:
        return None

    def append(history: list) -> bool:
        history.extend(text_history([{"role": "user", "content": blocks} for blocks in blocks_list]))
        return True

    saved = {}
    if await _mutate(conv_mgr, session_id, append, saved=saved):
        return saved["cid"]
    return None


async def replace_history(
    conv_mgr, session_id: str, retained: List[dict], *, source: List[dict], snapshot: dict,
) -> List[dict]:
    """只替换摘要覆盖的原历史，返回生成期间同一会话新追加的消息。"""
    appended = []

    def replace(history: List[dict]) -> bool:
        if history[:len(source)] != source:
            raise HistoryChanged("生成摘要期间会话历史已变化，取消写入")
        # 每次版本冲突都从新读到的历史取尾部，不重复拼接上次尝试的消息。
        appended[:] = history[len(source):]
        history[:len(source)] = retained
        return True

    if not await _mutate(conv_mgr, session_id, replace, expected_cid=snapshot.get("cid", "")):
        raise RuntimeError(f"无法持久化会话 {session_id} 的上下文")
    return appended


async def fill_content(
    conv_mgr,
    session_id: str,
    message_id: str,
    blocks: list, *, cid: str = "",
) -> bool:
    """按 content 里的消息id 块定位消息，补充尚未写入的图片描述。

    找不到目标消息时不写入,避免覆盖其他写入。
    """
    marker = f"{MESSAGE_ID_PREFIX}{message_id}"

    def append_blocks(history: list) -> bool:
        for item in history:
            if item.get("role") != "user":
                continue
            content = item.get("content")
            if not isinstance(content, list):
                continue
            if not content or content[-1].get("text") != marker:
                continue
            text = content[0]["text"]
            additions = [part["text"] for part in blocks if part["text"] not in text]
            if not additions:
                return False
            body = content[0]
            item["content"] = [{**body, "text": "\n".join([body["text"], *additions])}, *content[1:]]
            return True
        return False

    try:
        return await _mutate(conv_mgr, session_id, append_blocks, expected_cid=cid)
    except HistoryChanged:
        return False


async def image_content_blocks(components, event: AstrMessageEvent) -> List[dict]:
    """按核心流程生成仅在本次请求可见的图片块，由本轮事件管理临时文件。"""
    refs = image_refs_of(components)
    if not refs:
        return []

    request = ProviderRequest(prompt="")
    request.image_urls = refs
    await prepare_request_images(
        request,
        event,
        max_size=IMAGE_COMPRESS_DEFAULT_MAX_SIZE,
        prepared={},
        supports_image=True,
    )
    content = dump_messages(
        [Message.model_validate(await request.assemble_context())]
    )[0]["content"]
    return [
        {**block, "_no_save": True}
        for index, block in enumerate(content)
        if not (index == 0 and block.get("text") == "[图片]")
    ]
