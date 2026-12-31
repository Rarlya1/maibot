"""基于当前上下文的黑话机械匹配。"""

from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Optional, Sequence, Set, Tuple
from weakref import WeakKeyDictionary
import re
import threading
import time

from ..common.data_models.message_component_data_model import TextComponent
from ..services.message_word_frequency_service import load_high_frequency_terms
from ..storage import MemoryStore
from .context.messages import (
    ContentContextMessage, LLMContextMessage, ReferenceMessage, ReferenceMessageType, SessionBackedMessage,
)

MAX_JARGON_REFERENCE_MATCHES = 10
_HIGH_FREQUENCY_TERM_TTL_SECONDS = 60.0
_PLANNER_MESSAGE_PREFIX_RE = re.compile(r"^<message\b[^>]*>\s*", re.IGNORECASE)
_JARGON_REFERENCE_ITEM_RE = re.compile(r"^\s*(?:\d+\.\s*)?(?P<content>.+?)：")
_JARGON_REFERENCE_HEADER = "以下释义来自当前上下文中部分词汇的猜测含义，仅作理解聊天语境的参考，不一定为真，需要根据情景理解："
_JARGON_REFERENCE_DISPLAY_PREFIX = "<jargon>"


@dataclass(slots=True)
class _JargonCandidate:
    content: str
    meaning: str
    count: int


@dataclass(slots=True)
class _JargonMatch:
    content: str
    meaning: str
    score: float
    first_message_index: int
    jargon_count: int
    high_frequency_term: str
    high_frequency_rank: int
    high_frequency_count: int


@dataclass(slots=True)
class _HighFrequencyTermSummary:
    """高频词参与打分时实际用到的字段。"""

    term: str
    rank: int
    occurrence_count: int


# 高频词是慢变量，而每个规划轮次都会读取一次，因此按会话做短 TTL 缓存，
# 并用锁保护缓存字典，避免缓存被其他线程访问时出现并发写入。
_high_frequency_terms_cache: WeakKeyDictionary[
    MemoryStore, Dict[str, Tuple[float, Dict[str, _HighFrequencyTermSummary]]]
] = WeakKeyDictionary()
_high_frequency_terms_lock = threading.Lock()


def build_jargon_reference_message(
    *,
    store: MemoryStore,
    session_id: str,
    context_messages: Sequence[LLMContextMessage],
    limit: int = MAX_JARGON_REFERENCE_MATCHES,
    excluded_contents: Optional[Set[str]] = None,
) -> ReferenceMessage | None:
    """根据当前上下文中其他用户消息，构造一条黑话参考消息。"""

    matched_jargons = match_jargons_for_context(
        store=store,
        session_id=session_id,
        context_messages=context_messages,
        limit=limit,
    )
    excluded_content_keys = {_normalize_match_text(content) for content in excluded_contents or set()}
    matched_jargons = [
        match for match in matched_jargons if _normalize_match_text(match.content) not in excluded_content_keys
    ]
    if not matched_jargons:
        return None

    reference_lines = [_JARGON_REFERENCE_HEADER]
    for match in matched_jargons:
        reference_lines.append(f"{match.content}：{match.meaning}")

    return ReferenceMessage(
        content="\n".join(reference_lines),
        timestamp=datetime.now(),
        reference_type=ReferenceMessageType.JARGON,
        remaining_uses_value=None,
        display_prefix=_JARGON_REFERENCE_DISPLAY_PREFIX,
        jargon_entries=tuple((match.content, match.meaning) for match in matched_jargons),
    )


def extract_jargon_reference_contents(messages: Sequence[LLMContextMessage | str]) -> Set[str]:
    """从已有黑话参考消息或宿主 system 提示段落中提取已注入过的词条内容。"""

    contents: Set[str] = set()
    for message in messages:
        if isinstance(message, ReferenceMessage) and message.reference_type == ReferenceMessageType.JARGON:
            content = message.content
        elif isinstance(message, str) and is_jargon_reference_text(message):
            content = message
        else:
            continue
        for line in content.splitlines():
            if line.strip() == _JARGON_REFERENCE_HEADER:
                continue
            match = _JARGON_REFERENCE_ITEM_RE.match(line)
            if match:
                contents.add(match.group("content").strip())
    return contents


def is_jargon_reference_text(content: object) -> bool:
    """判断一段文本是否是黑话参考消息。"""

    text = _PLANNER_MESSAGE_PREFIX_RE.sub("", str(content or "").strip(), count=1).lstrip()
    return text.startswith((_JARGON_REFERENCE_DISPLAY_PREFIX, _JARGON_REFERENCE_HEADER, f"# 群内黑话\n{_JARGON_REFERENCE_HEADER}"))


def match_jargons_for_context(
    *,
    store: MemoryStore,
    session_id: str,
    context_messages: Sequence[LLMContextMessage],
    limit: int = MAX_JARGON_REFERENCE_MATCHES,
) -> List[_JargonMatch]:
    """返回当前上下文机械命中的黑话，按权重取前若干条。"""

    normalized_limit = max(1, int(limit))
    user_texts = _extract_other_user_texts(context_messages)
    if not user_texts:
        return []

    # 共享组和全局词条只共享释义，词频始终取当前会话。
    candidates = [
        _JargonCandidate(item["content"].strip(), item["meaning"].strip(), item["count"])
        for item in store.list_injectable_jargons(session_id) if item["meaning"].strip()
    ]
    if not candidates:
        return []

    high_frequency_terms = _load_high_frequency_terms(store, session_id)
    matches_by_content: Dict[str, _JargonMatch] = {}
    for message_index, text in enumerate(user_texts):
        normalized_text = _normalize_match_text(text)
        if not normalized_text:
            continue

        for candidate in candidates:
            content_key = _normalize_match_text(candidate.content)
            if not content_key or content_key in matches_by_content:
                continue
            if content_key not in normalized_text:
                continue

            high_frequency_term = high_frequency_terms.get(content_key)
            high_frequency_rank = high_frequency_term.rank if high_frequency_term else 0
            high_frequency_count = high_frequency_term.occurrence_count if high_frequency_term else 0
            matches_by_content[content_key] = _JargonMatch(
                content=candidate.content,
                meaning=candidate.meaning,
                score=_calculate_match_score(
                    candidate_count=candidate.count,
                    first_message_index=message_index,
                    high_frequency_rank=high_frequency_rank,
                    high_frequency_count=high_frequency_count,
                    hit_high_frequency=high_frequency_term is not None,
                ),
                first_message_index=message_index,
                jargon_count=candidate.count,
                high_frequency_term=high_frequency_term.term if high_frequency_term else "",
                high_frequency_rank=high_frequency_rank,
                high_frequency_count=high_frequency_count,
            )

    return sorted(
        matches_by_content.values(),
        key=lambda item: (
            -item.score,
            item.first_message_index,
            -len(item.content),
            item.content,
        ),
    )[:normalized_limit]


def _load_high_frequency_terms(store: MemoryStore, session_id: str) -> Dict[str, _HighFrequencyTermSummary]:
    """读取该会话的高频词表，命中短 TTL 缓存时直接返回。"""

    normalized_session_id = session_id.strip()
    if not normalized_session_id:
        return {}

    now = time.monotonic()
    with _high_frequency_terms_lock:
        sessions = _high_frequency_terms_cache.setdefault(store, {})
        cached = sessions.get(normalized_session_id)
        if cached is not None and now - cached[0] < _HIGH_FREQUENCY_TERM_TTL_SECONDS:
            return cached[1]

    terms_by_key = {
        term: _HighFrequencyTermSummary(term, item["rank"], item["count"])
        for term, item in load_high_frequency_terms(store, normalized_session_id).items() if term
    }
    with _high_frequency_terms_lock:
        expired_session_ids = [
            session_key for session_key, (cached_at, _) in sessions.items()
            if now - cached_at >= _HIGH_FREQUENCY_TERM_TTL_SECONDS
        ]
        for session_key in expired_session_ids:
            sessions.pop(session_key, None)
        sessions[normalized_session_id] = (now, terms_by_key)
    return terms_by_key


def _extract_other_user_texts(context_messages: Sequence[LLMContextMessage]) -> List[str]:
    texts: List[str] = []
    seen_message_ids: Set[str] = set()
    for message in context_messages:
        if isinstance(message, SessionBackedMessage):
            original_message = message.original_message
            if message.source_kind != "user" or original_message.is_bot or original_message.is_notify:
                continue
        elif not isinstance(message, ContentContextMessage) or message.source_kind != "host_user":
            continue
        message_id = message.message_id
        if message_id:
            if message_id in seen_message_ids:
                continue
            seen_message_ids.add(message_id)

        text = _extract_text_from_message(message)
        if text:
            texts.append(text)
    return texts


def _extract_text_from_message(message: ContentContextMessage) -> str:
    text_parts: List[str] = []
    is_first_text_component = True
    for component in message.raw_message.components:
        if not isinstance(component, TextComponent):
            continue
        text = component.text
        if is_first_text_component:
            text = _PLANNER_MESSAGE_PREFIX_RE.sub("", text, count=1)
            is_first_text_component = False
        if text.strip():
            text_parts.append(text)
    return " ".join(" ".join(text_parts).split()).strip()


def _normalize_match_text(text: object) -> str:
    return " ".join(str(text or "").strip().lower().split())


def _calculate_match_score(
    *,
    candidate_count: int,
    first_message_index: int,
    high_frequency_rank: int,
    high_frequency_count: int,
    hit_high_frequency: bool,
) -> float:
    high_frequency_score = 0.0
    if hit_high_frequency:
        high_frequency_score = 1000.0 + high_frequency_count * 2.0
        if high_frequency_rank > 0:
            high_frequency_score += max(0.0, 100.0 - high_frequency_rank)
    return candidate_count + high_frequency_score - first_message_index * 0.01
