"""将工具式 Planner 遗漏的动作补成标准工具调用。"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

import asyncio
import json
import time
import uuid

from ...astrbot_compat.core.tooling import Provider
from ...astrbot_compat.utils import get_prompt
from ..common.logger import get_logger
from ..core.tooling import filter_tool_arguments
from ..llm_models.payload_content.context_item import (
    ContextItem, ContextItemMeta, ContextToolCall, FunctionCallItem, get_response_text, get_response_tool_calls,
)
from ..llm_models.payload_content.tool_option import ToolDefinitionInput, normalize_tool_options
from .context.messages import ContentContextMessage, LLMContextMessage, SessionBackedMessage

logger = get_logger("maisaka_planner_action_judge")

JUDGE_TIMEOUT_SECONDS = 10.0
JUDGE_SOURCE = "action_judge"


@dataclass(frozen=True)
class PlannerActionJudgment:
    """判断结果和独立请求开销，保留在 Planner 预览中。"""

    tool_call: FunctionCallItem
    metadata: Dict[str, Any]


def build_recent_chat_context(
    chat_history: Sequence[LLMContextMessage], *, include_session_ids: bool = False,
) -> List[Dict[str, str]]:
    """只取最近五条真实聊天消息，排除通知、工具和内部上下文。"""
    recent = []
    for message in reversed(chat_history):
        if isinstance(message, SessionBackedMessage) and not message.original_message.is_notify:
            entry = {"text": message.render_visible_text()}
            if include_session_ids:
                entry["session_id"] = message.original_message.session_id
        elif not include_session_ids and isinstance(message, ContentContextMessage) and message.source_kind in {
            "host_user", "host_assistant",
        }:
            entry = {"text": message.render_visible_text()}
        else:
            continue
        recent.append(entry)
        if len(recent) == 5:
            break
    return list(reversed(recent))


async def complete_missing_planner_action(
    output_items: Sequence[ContextItem],
    tool_definitions: Sequence[ToolDefinitionInput],
    *,
    session_id: str,
    logical_turn_id: Optional[str],
    chat_history: Sequence[LLMContextMessage] = (),
    provider: Provider,
) -> Optional[PlannerActionJudgment]:
    """仅对有正文、无工具调用的响应进行一次短分类，不重跑 Planner。"""
    content = get_response_text(output_items).strip()
    if not content or get_response_tool_calls(output_items):
        return None
    tools = {tool.name: tool for tool in normalize_tool_options(list(tool_definitions)) or []}
    if "reply" not in tools or "wait" not in tools:
        return None

    # Focus 没有默认聊天；用实际工具声明中的路由枚举限制目标，不猜测会话归属。
    reply_schema = tools["reply"].parameters_schema
    wait_schema = tools["wait"].parameters_schema
    reply_routes = (reply_schema or {}).get("properties", {}).get("session_id", {}).get("enum", [])
    wait_routes = (wait_schema or {}).get("properties", {}).get("session_id", {}).get("enum", [])
    routes = [sid for sid in reply_routes if sid in wait_routes]
    if (reply_routes or wait_routes) and not routes:
        raise ValueError("Planner 动作判断没有同时允许 reply 和 wait 的真实会话")

    payload: Dict[str, Any] = {
        "recent_chat": await asyncio.to_thread(build_recent_chat_context, chat_history, include_session_ids=bool(routes)),
        "planner_text": content,
    }
    judge_prompt = get_prompt("planner_action_judge")
    if routes:
        payload["reply_sessions"] = routes
        judge_prompt += "\n" + get_prompt("planner_action_judge_focus")
    started = time.perf_counter()
    try:
        async with asyncio.timeout(JUDGE_TIMEOUT_SECONDS):
            result = await provider.text_chat(
                prompt=json.dumps(payload, ensure_ascii=False),
                session_id=session_id,
                system_prompt=judge_prompt,
                contexts=[],
                temperature=0,
            )
    except TimeoutError as e:
        # `asyncio.timeout` 抛的是裸 `TimeoutError`,字符串为空,上层只能记到
        # 「决策异常: 」这种没有信息量的日志。这里补上是哪个环节超时的。
        raise TimeoutError(
            f"Planner 动作判断超时(>{JUDGE_TIMEOUT_SECONDS:g}s),session={session_id}"
        ) from e
    decision = (result.completion_text or "").strip()
    if result.tools_call_name:
        raise ValueError("Planner 动作判断器应只返回 JSON 对象，不应调用工具")
    try:
        parsed = json.loads(decision)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Planner 动作判断器返回了无效 JSON：{decision!r}") from exc
    if not isinstance(parsed, dict) or "action" not in parsed:
        raise ValueError(f"Planner 动作判断器返回了无效字段：{decision!r}")
    action = parsed["action"]
    decision_properties = {"action": {}}
    if action == "reply" and routes:
        decision_properties["session_id"] = {}
    parsed = filter_tool_arguments(parsed, {"properties": decision_properties})
    arguments: Dict[str, Any] = {}
    if action == "wait" and set(parsed) == {"action"}:
        if routes:
            arguments["session_id"] = routes[0]
    elif action == "reply" and not routes and set(parsed) == {"action"}:
        pass
    elif action == "reply" and routes and set(parsed) == {"action", "session_id"} and parsed["session_id"] in routes:
        arguments["session_id"] = parsed["session_id"]
    else:
        raise ValueError(f"Planner 动作判断器返回了无效选项：{decision!r}")
    if action == "reply":
        arguments["chat_anlyze"] = content

    turn_id = logical_turn_id or next(
        (item.meta.logical_turn_id for item in output_items if item.meta.logical_turn_id), uuid.uuid4().hex,
    )
    call = FunctionCallItem(
        meta=ContextItemMeta.create(logical_turn_id=turn_id),
        tool_call=ContextToolCall.create(
            call_id="call_action_judge_" + uuid.uuid4().hex,
            func_name=action,
            args=arguments,
            extra_content={"tool_call_source": JUDGE_SOURCE, "tool_call_source_label": "轻量判断器补全"},
        ),
    )
    model_name = provider.get_model()
    duration_ms = round((time.perf_counter() - started) * 1000, 2)
    logger.info(
        "Planner 正文动作补全: session=%s action=%s call_id=%s model=%s 耗时=%.0fms",
        session_id, action, call.tool_call.call_id, model_name, duration_ms,
    )
    metadata = {"action": action, "model_name": model_name, "duration_ms": duration_ms}
    if result.usage is not None:
        metadata.update(prompt_tokens=result.usage.input, completion_tokens=result.usage.output)
    return PlannerActionJudgment(call, metadata)
