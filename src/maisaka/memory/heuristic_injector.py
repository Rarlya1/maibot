"""Maisaka 启发式长期记忆自然拉起服务。"""

from __future__ import annotations

from dataclasses import dataclass, field
from time import time
from typing import Dict, List, Optional, Sequence, Set
import json

from ....astrbot_compat.adapters.memory_model import LLMServiceClient
from ....astrbot_compat.core.entries import _normalise_content, history_sender
from ....astrbot_compat.utils import context_summary_text, load_history
from ....astrbot_compat.utils.persist import QUOTED_MESSAGE_HEAD, _anchor_of
from ...chat.message_receive.message import MessageInfo, SessionMessage, UserInfo
from ...common.data_models.message_component_data_model import AtComponent, ReplyComponent
from ...common.logger import get_logger
from ...common.prompt_i18n import load_prompt
from ...config.config import global_config, parse_session_id
from ...services.memory_service import MemoryHit, MemoryService
from ..scenes.factory import get_scene, is_group_session_id

logger = get_logger("maisaka_heuristic_memory")

HEURISTIC_MEMORY_REFERENCE_MARKER = "【启发式记忆-内部参考】"
_SOURCE_CHAT_SUMMARY_PREFIX = "chat_summary:"
_SOURCE_PERSON_FACT_PREFIX = "person_fact:"


@dataclass
class HeuristicMemoryRecallState:
    """单个聊天流的启发式记忆运行时状态。"""

    last_recall_at: float = 0.0
    last_message_count: int = 0
    cached_hits: List[MemoryHit] = field(default_factory=list)
    anchor: str = ""
    scope: List[str] = field(default_factory=list)
    cache_expires_at: float = 0.0


@dataclass(frozen=True)
class HeuristicMemoryContext:
    """一次启发式记忆召回的上下文。"""

    session_id: str
    recent_messages: List[SessionMessage]
    shared_chat_ids: List[str]
    active_person_ids: Set[str] = field(default_factory=set)
    total_message_count: int = 0


class HeuristicMemoryInjector:
    """根据当前聊天流印象自然拉起长期记忆。"""

    def __init__(self, service: MemoryService) -> None:
        self._service = service
        self._states: Dict[str, HeuristicMemoryRecallState] = {}
        self._impression_client = LLMServiceClient(
            task_name="utils",
            request_type="heuristic_memory_impression",
        )

    async def build_injection_message(
        self, session_id: str, pending: Optional[List[SessionMessage]] = None,
    ) -> List[MemoryHit]:
        """从会话历史与尚未提交的本轮消息构造聊天印象，保留命中供正文召回去重。"""

        config = global_config.memory_tuning
        if not config.heuristic_recall_enabled:
            self.clear_session_reference(session_id)
            return []

        window_size = max(2, config.heuristic_window_size)
        history = await load_history(self._service.plugin.context.conversation_manager, session_id)
        # 摘要条与工具往返不是真实会话消息。待处理消息在宿主提交后不再重复计数。
        pending = [message for message in pending or () if message.session_id == session_id and not message.is_notify]
        pending_ids = {message.message_id for message in pending if message.message_id}
        messages = [
            item for item in history
            if item.get("role") in {"user", "assistant"} and not item.get("tool_calls") and not item.get("is_notify")
            and context_summary_text(item) is None and _anchor_of(item) not in pending_ids
        ]
        total_message_count = len(messages) + len(pending)
        if total_message_count < window_size:
            self._states.pop(session_id, None)
            return []

        recent_messages: List[SessionMessage] = []
        for item in messages[max(0, total_message_count - window_size):]:
            content = _normalise_content(item.get("content"))
            message_id = _anchor_of(item)
            sender_id = ""
            sender = global_config.bot.nickname if item["role"] == "assistant" else ""
            if isinstance(content, list):
                if message_id:
                    sender_id, sender = history_sender(content)
                    content = content[:-1]
                content = "\n".join(
                    part["text"] for part in content
                    if not part["text"].startswith((QUOTED_MESSAGE_HEAD, "<system_reminder>"))
                )
            elif message_id:
                content = content.rpartition("\n")[0]
            recent_messages.append(SessionMessage(
                message_id=message_id, session_id=session_id, processed_plain_text=content,
                message_info=MessageInfo(user_info=UserInfo(user_id=sender_id, user_nickname=sender)),
            ))
        recent_messages.extend(pending[-window_size:])
        if not config.cross_chat_enabled:
            # 跨会话开关关闭时，除当前会话外一律拒绝——常规路径 `chat_ids`
            # 里由 `memory_shared_enabled` / 共享组扩进来的会话不能照单全收
            shared_chat_ids = [session_id]
        else:
            scene = get_scene(is_group_session_id(session_id))
            allowed = {
                chat_id
                for chat_id in await self._service.chat_ids()
                if scene.allows_memory_from(is_group_session_id(chat_id))
            }
            # 当前会话永远在内：它可能还没写过记忆、不在库表里，但本会话自己的
            # 段落与 episode 必须能查到（上游 `_is_chat_memory_allowed` 先放行当前会话）
            shared_chat_ids = sorted(allowed | {session_id})
        context = HeuristicMemoryContext(
            session_id=session_id,
            recent_messages=recent_messages,
            shared_chat_ids=shared_chat_ids,
            active_person_ids=self._collect_active_person_ids(recent_messages),
            total_message_count=total_message_count,
        )
        anchors = [anchor for item in messages if (anchor := _anchor_of(item))]
        anchors.extend(message.message_id for message in pending if message.message_id)
        state = self._states.get(session_id)
        if (state is None or total_message_count < state.last_message_count
                or (state.anchor and state.anchor not in anchors) or state.scope != shared_chat_ids):
            state = self._states[session_id] = HeuristicMemoryRecallState()
        now = time()
        cache_ttl = config.heuristic_cache_ttl_seconds
        if state.cached_hits and cache_ttl > 0 and now < state.cache_expires_at:
            return [hit for hit in state.cached_hits if self._is_hit_allowed(hit, context)]

        if not self._can_trigger(
            state=state,
            total_message_count=context.total_message_count,
            now=now,
            min_interval_seconds=config.heuristic_min_interval,
            min_new_messages=config.heuristic_min_new_messages,
        ):
            self.clear_session_reference(session_id)
            return []

        self.clear_session_reference(session_id)
        impression = await self._build_chat_impression(context)
        if not impression:
            return []
        hits = await self._search_related_memory(impression, context)

        state.scope = shared_chat_ids
        state.last_recall_at = now
        state.last_message_count = total_message_count
        state.anchor = anchors[-1] if anchors else ""
        state.cached_hits = hits if cache_ttl > 0 else []
        state.cache_expires_at = now + cache_ttl if cache_ttl > 0 else 0.0
        if hits:
            logger.info(
                f"启发式记忆自然拉起成功: session_id={session_id} "
                f"hits={len(hits)} total_messages={total_message_count}"
            )
        return hits

    def clear_session_reference(self, session_id: str) -> None:
        """清理当前会话的本轮注入参考。"""

        state = self._states.get(session_id)
        if state is None:
            return
        state.cached_hits = []
        state.cache_expires_at = 0.0

    @staticmethod
    def _can_trigger(
        *,
        state: HeuristicMemoryRecallState,
        total_message_count: int,
        now: float,
        min_interval_seconds: int,
        min_new_messages: int,
    ) -> bool:
        if state.last_message_count <= 0:
            return True
        if min_interval_seconds > 0 and now - state.last_recall_at < min_interval_seconds:
            return False
        return total_message_count - state.last_message_count >= min_new_messages

    async def _build_chat_impression(self, context: HeuristicMemoryContext) -> str:
        platform, item_id, chat_type = parse_session_id(context.session_id)
        parts = [f"chat_type: {chat_type}", f"platform: {platform}"]
        if chat_type == "group":
            parts.append(f"group_id: {item_id}")
        elif chat_type == "private":
            parts.append(f"user_id: {item_id}")
        prompt = load_prompt(
            "heuristic_memory_impression",
            chat_identity="\n".join(parts),
            message_window=self._format_message_window(context.recent_messages),
        )
        result = await self._impression_client.generate_response(prompt)
        return str(result.response or "").strip()

    async def _search_related_memory(
        self,
        impression: str,
        context: HeuristicMemoryContext,
    ) -> List[MemoryHit]:
        _, item_id, chat_type = parse_session_id(context.session_id)
        limit = global_config.memory_tuning.heuristic_recall_limit
        search_limit = limit * 4
        result = await self._service.search(
            impression,
            limit=min(20, search_limit),
            mode="search",
            chat_id=context.session_id,
            shared_chat_ids=context.shared_chat_ids,
            user_id=item_id if chat_type == "private" else "",
            group_id=item_id if chat_type == "group" else "",
        )
        if not result.success:
            raise RuntimeError(result.error)
        if result.filtered:
            return []

        # 内核已按会话投影同文段落；不从全局哈希反查其他会话的来源。
        filtered: List[MemoryHit] = []
        seen_hashes: Set[str] = set()
        for hit in result.hits:
            if not self._is_hit_allowed(hit, context):
                continue
            dedup_key = hit.hash_value or hit.content
            if dedup_key in seen_hashes:
                continue
            seen_hashes.add(dedup_key)
            filtered.append(hit)
            if len(filtered) >= limit:
                break
        return filtered

    @staticmethod
    def _is_hit_allowed(hit: MemoryHit, context: HeuristicMemoryContext) -> bool:
        metadata = hit.metadata
        source = str(metadata.get("source") or hit.source).strip()
        source_type = str(metadata.get("source_type") or "").strip()
        chat_id = str(metadata.get("chat_id") or "").strip()
        person_id = str(metadata.get("person_id") or "").strip()
        if not person_id:
            person_ids = metadata.get("person_ids")
            if isinstance(person_ids, list):
                person_id = next((str(item).strip() for item in person_ids if str(item).strip()), "")
        if not person_id and source.startswith(_SOURCE_PERSON_FACT_PREFIX):
            person_id = source[len(_SOURCE_PERSON_FACT_PREFIX) :].strip()

        if hit.hit_type == "episode":
            return source == f"{_SOURCE_CHAT_SUMMARY_PREFIX}{context.session_id}"

        if source_type == "person_fact" or source.startswith(_SOURCE_PERSON_FACT_PREFIX):
            return person_id in context.active_person_ids and (not chat_id or chat_id == context.session_id)

        if not chat_id and source.startswith(_SOURCE_CHAT_SUMMARY_PREFIX):
            chat_id = source[len(_SOURCE_CHAT_SUMMARY_PREFIX) :].strip()
        return chat_id in context.shared_chat_ids

    @staticmethod
    def _collect_active_person_ids(messages: Sequence[SessionMessage]) -> Set[str]:
        person_ids: Set[str] = set()
        for message in messages:
            # 宿主的人物键以完整会话为平台，同一用户在群聊与私聊中的事实分开。
            user_ids = {message.sender_id}
            for component in message.raw_message.components:
                if isinstance(component, AtComponent):
                    user_ids.add(component.target_user_id)
                elif isinstance(component, ReplyComponent) and component.target_message_sender_id:
                    user_ids.add(component.target_message_sender_id)
            for user_id in user_ids:
                if message.session_id and user_id:
                    person_ids.add(json.dumps([message.session_id, user_id], ensure_ascii=False, separators=(",", ":")))
        return person_ids

    @staticmethod
    def _format_message_window(messages: Sequence[SessionMessage]) -> str:
        lines: List[str] = []
        for message in messages:
            sender = message.sender_name or message.sender_id or "unknown_user"
            text = message.processed_plain_text.strip()
            if not text:
                continue
            text = text.replace("\r", " ").replace("\n", " ")
            if len(text) > 220:
                text = text[:220].rstrip() + "..."
            lines.append(f"- {sender}: {text}")
        return "\n".join(lines) if lines else "no text messages available"

    @staticmethod
    def _format_reference(hits: Sequence[MemoryHit], *, max_chars: int) -> str:
        if not hits:
            return ""
        lines = [
            HEURISTIC_MEMORY_REFERENCE_MARKER,
            "Internal long-term memory recalled from the current chat impression. Use it only as reasoning context; do not quote it verbatim to the user.",
            "",
        ]
        for index, hit in enumerate(hits, start=1):
            content = str(hit.content or "").strip().replace("\r", " ").replace("\n", " ")
            if not content:
                continue
            if len(content) > 180:
                content = content[:180].rstrip() + "..."
            lines.append(f"{index}. {content}")

        reference = "\n".join(lines).strip()
        if len(reference) <= max_chars:
            return reference
        return reference[:max_chars].rstrip() + "..."
