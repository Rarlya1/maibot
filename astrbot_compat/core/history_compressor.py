"""宿主会话历史与 Planner 共用的压缩快照。"""

from astrbot.core.utils.session_lock import session_lock_manager
from math import ceil
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple
import asyncio

from ..adapters.compaction import project_messages
from .entries import entry_blocks
from .tooling import Provider
from ..utils.persist import (
    CONTEXT_SUMMARY_MARKER, HistoryChanged, _anchor_of, context_summary_text, load_history, replace_history,
)
from ...src.common.logger import get_logger
from ...src.maisaka.context.compaction import ContextSummaryMessage, PlannerRequestSnapshot, build_context_summary

if TYPE_CHECKING:
    from .planner_tools import PlannerTurn
    from ...src.maisaka.runtime import ChatRuntime

logger = get_logger("maisaka_history_compressor")


_HISTORY_ROLES = ("user", "assistant", "tool")
CONTEXT_RESTORE_FILL_RATIO = 0.5
MIN_RETAINED_CHAT_MESSAGES = 5

# 沿用上游 `context/post_processor.process_chat_history_after_cycle()` 的保留比例。
# 插件触发压缩时同时统计已结束的工具往返，裁切点不得落在工具轮次中间。
TRIM_TARGET_RATIO = 0.2


def trim_history(
    history: list,
    max_context_size: int,
    trimmed_count: Optional[int],
    trimmed_anchor: str = "",
    *, removed: Optional[List[dict]] = None,
    tool_history: Optional[Dict[str, List[dict]]] = None,
    host_tool_count: int = 0,
) -> tuple[list[dict], int, str]:
    """按周期裁掉旧历史前缀，返回保留项、新的已裁条数与新的锚点。

    真实消息与其关联的 Planner 工具调用、回执合计达到 `max_context_size` 时，
    真实消息裁到 `max(MIN_RETAINED_CHAT_MESSAGES, int(base * TRIM_TARGET_RATIO))`。
    `tool_history` 是本次选窗的工作副本，按触发消息整组裁切，不拆分调用和回执。
    裁切位点只统计真实消息，工具往返不占用宿主 conversation 的位置。

    `trimmed_count` 为 None 时按上游 `_restore_recent_context_from_db()` 只回灌
    半窗真实消息。其余值是已跳过的真实消息数，
    冷启动时仅跳过前缀；宿主历史满窗时对完整前缀生成摘要，提交后位点归零。

    `trimmed_anchor` 是已裁前缀**最后一个 id 锚点**（`消息id：` 的值）。只按长度
    判前缀是否有效不够：`/reset` 把 conversation 清空后会再次长起来，一旦新历史
    长过旧的 `trimmed_count`，那个位点就会把新消息的前若干条静默跳过。锚点对不上
    说明这已经是另一段历史，位点作废、从头累计。
    """
    usable = [
        item
        for item in (history or [])
        if isinstance(item, dict)
        and item.get("role") in _HISTORY_ROLES
        and item["role"] != "tool" and not item.get("tool_calls")
        and context_summary_text(item) is None
    ]
    if max_context_size <= 0:
        return usable, 0, ""
    if tool_history is None:
        tool_history = {}
    anchors = [_anchor_of(item) if item["role"] == "user" else "" for item in usable]
    tool_count = sum(len(tool_history[mid]) for mid in anchors if mid in tool_history)
    full = len(usable) + tool_count + host_tool_count >= max_context_size
    if full:
        trimmed_count = 0
    elif trimmed_count is None:
        restore_limit = max(1, ceil(max_context_size * CONTEXT_RESTORE_FILL_RATIO))
        trimmed_count = max(0, len(usable) - restore_limit)
    elif trimmed_count > len(usable):
        # conversation 被外部清空或回滚过，旧位点失效，从头累计。
        trimmed_count = 0
    boundary_anchor = next(
        (anchor for item in reversed(usable[:trimmed_count]) if (anchor := _anchor_of(item))),
        "",
    )
    if trimmed_anchor and boundary_anchor != trimmed_anchor:
        trimmed_count = 0
        boundary_anchor = ""
    kept = usable[trimmed_count:]
    if not full:
        return kept, trimmed_count, boundary_anchor
    target = max(MIN_RETAINED_CHAT_MESSAGES, int(max_context_size * TRIM_TARGET_RATIO))
    prefix = kept[:-target]
    # 最近真实消息优先，已完成的工具链另保留至多一个目标窗口，按锚点从新向旧选取。
    tool_budget = min(target, max_context_size - min(len(kept), target) - 1)
    retained = set()
    for mid in reversed(anchors[-target:]):
        if mid not in tool_history:
            continue
        tool_budget -= len(tool_history[mid])
        if tool_budget < 0:
            break
        retained.add(mid)
    remaining = len(prefix)
    for item in history:
        if item.get("role") not in _HISTORY_ROLES or context_summary_text(item) is not None:
            continue
        if item["role"] == "tool" or item.get("tool_calls"):
            if host_tool_count and removed is not None:
                removed.append(item)
            continue
        if remaining:
            if removed is not None:
                removed.append(item)
            remaining -= 1
        mid = _anchor_of(item) if item["role"] == "user" else ""
        if mid in tool_history and mid not in retained:
            exchange = tool_history.pop(mid)
            if removed is not None:
                removed.extend(exchange)
    new_anchor = next(
        (anchor for item in reversed(prefix) if (anchor := _anchor_of(item))),
        boundary_anchor,
    )
    return kept[-target:], trimmed_count + len(prefix), new_anchor


async def maintain_history(
    conv_mgr, session_id: str, max_context_size: int, entries: List[dict], *,
    trimmed_count: Optional[int], trimmed_anchor: str, tool_history: Optional[Dict[str, List[dict]]],
    provider: Optional[Provider], cid: str = "",
    runtime: Optional["ChatRuntime"] = None, turn: Optional["PlannerTurn"] = None,
) -> Tuple[List[dict], List[dict], Optional[dict], int, str]:
    """锁内取快照，锁外生成摘要，提交时保留同期追加的消息。"""
    snapshot = {}
    async with session_lock_manager.acquire_lock(session_id):
        source = await load_history(conv_mgr, session_id, snapshot=snapshot)
    if cid and snapshot.get("cid") != cid:
        raise HistoryChanged("会话已切换，取消旧会话维护")
    request = runtime.planner_request_snapshot if runtime is not None else None
    if request is not None and (
        request.cid != snapshot.get("cid", "") or request.provider is not provider
        or source[:len(request.source)] != request.source
    ):
        runtime.planner_request_snapshot = request = None
    summary = next((m for m in reversed(source) if context_summary_text(m) is not None), None)
    selected = dict(tool_history) if tool_history else {}
    host_tool_count = sum(1 for item in source if item.get("tool_calls") or item["role"] == "tool")
    removed = []
    history, trimmed, anchor = trim_history(
        source, max_context_size, trimmed_count, trimmed_anchor,
        removed=removed, tool_history=selected, host_tool_count=host_tool_count,
    )

    def restore_tools(messages: List[dict]) -> List[dict]:
        restored = []
        for item in messages:
            restored.append(item)
            if item["role"] == "user" and (mid := _anchor_of(item)) in selected:
                restored.extend(exchange.copy() for exchange in selected[mid])
        return restored

    restored = restore_tools(history)
    # 冷启动先让 Planner 看见近期原文，拿到真实请求前缀后再提交裁切。
    defer_compaction = bool(removed) and provider is not None and request is None
    compact = bool(removed) and not defer_compaction
    if compact:
        if request is not None:
            try:
                # 宿主重读后对象身份不同；先按原始位置、消息编号和工具调用编号找回覆盖关系。
                recent = [*restored, *({"role": "user", "content": entry_blocks(item)} for item in entries)]
                projected = await asyncio.to_thread(project_messages, [*removed, *recent], session_id)
                covered_ids = {id(source[i]) for i in request.selected_indices}
                previous = ContextSummaryMessage(content=context_summary_text(summary), timestamp=None) if summary else None
                covered = [previous] if previous is not None and id(summary) in covered_ids else []
                source_ids = {id(item) for item in source}
                for item in [*removed, *recent]:
                    if id(item) in covered_ids or _anchor_of(item) in request.message_ids:
                        covered.extend(projected[id(item)])
                    elif id(item) not in source_ids:
                        # 宿主与 Planner 可能恰好使用相同的调用编号，两条链只各自配对。
                        if item.get("tool_call_id") in request.tool_call_ids:
                            covered.extend(projected[id(item)])
                        elif calls := item.get("tool_calls"):
                            covered.extend(
                                message for call, message in zip(calls, projected[id(item)], strict=True)
                                if call["id"] in request.tool_call_ids
                            )
                result = await build_context_summary(
                    [message for item in removed for message in projected[id(item)]],
                    planner_snapshot=PlannerRequestSnapshot(request, tuple(covered)), previous_summary=previous,
                    recent_messages=[message for item in recent for message in projected[id(item)]], session_id=session_id,
                )
            except Exception:
                logger.exception("上下文压缩失败，保留上份摘要并裁切本批旧原文")
            else:
                summary = {"role": "user", "content": [{"type": "text", "text": CONTEXT_SUMMARY_MARKER + result.content}]}
        retained = [m for m in source if m["role"] == "system"]
        if summary is not None:
            retained.append(summary)
        retained.extend(history)
    else:
        retained = source
    if compact or snapshot.get("images_removed"):
        try:
            appended = await replace_history(conv_mgr, session_id, retained, source=source, snapshot=snapshot)
        except HistoryChanged:
            if turn is None:
                raise
            # Planner 仍需本轮上下文；历史被改写时只读取新窗口，不再请求旧摘要。
            snapshot = {}
            async with session_lock_manager.acquire_lock(session_id):
                source = await load_history(conv_mgr, session_id, snapshot=snapshot)
            selected = dict(tool_history) if tool_history else {}
            history, trimmed, anchor = trim_history(source, max_context_size, None, tool_history=selected)
            restored = restore_tools(history)
            summary = next((m for m in reversed(source) if context_summary_text(m) is not None), None)
            defer_compaction = True
            logger.debug(f"会话历史已改写，Planner 重新选窗: session={session_id}")
        else:
            if appended:
                recent, _, _ = trim_history(appended, 0, 0)
                history.extend(recent)
                restored.extend(restore_tools(recent))
            if compact:
                trimmed, anchor = 0, ""
                logger.info(
                    f"上下文压缩完成: session={session_id} 宿主={len(source)}->{len(retained)} "
                    f"同期追加={len(appended)} 保留聊天={len(history)} 保留工具={len(restored) - len(history)}"
                )
            source = [*retained, *appended]
        if compact and runtime is not None and runtime.planner_request_snapshot is request:
            runtime.planner_request_snapshot = None
    if turn is not None:
        turn.conversation_id = snapshot.get("cid", "")
        turn.history_source = source
    if tool_history and not defer_compaction:
        active = {_anchor_of(item) for item in history if item["role"] == "user"}
        active.update(item["message_id"] for item in entries)
        for mid in tool_history.keys() - (selected.keys() & active):
            del tool_history[mid]
    return history, restored, summary, trimmed, anchor
