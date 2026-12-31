"""对齐上游 `src/core/tooling.py`：模型与工具的类型入口。

上游 `maisaka/` 从 `src/core/tooling` 取 `ToolSpec` / `ToolInvocation` /
`ToolExecutionResult`，从 `src/llm_models/` 取消息与响应类型。插件的这些类型由
AstrBot 提供，名字与形状不同（`FunctionTool` / `ToolSet` / `LLMResponse` /
`ToolCallsResult`），因此在本模块统一转出，`maisaka/` 只认这里。
"""

from astrbot.api.provider import Provider
from astrbot.core.agent.events import TurnStatus
from astrbot.core.agent.input import PlainInput
from astrbot.core.agent.message import (
    AssistantMessageSegment,
    TextPart,
    ToolCall,
    ToolCallMessageSegment,
)
from astrbot.core.agent.tool import FunctionTool, ToolSet
from astrbot.core.platform.agent_wakeup_event import AgentWakeupEvent
from astrbot.core.provider.entities import LLMResponse, ToolCallsResult
from typing import List, Tuple
import json
import uuid

from ...src.llm_models.payload_content.context_item import ContextToolCall, ModelOutputItem, build_portable_output_items

__all__ = [
    "AgentWakeupEvent",
    "PlainInput",
    "TurnStatus",
    "AssistantMessageSegment",
    "FunctionTool",
    "LLMResponse",
    "Provider",
    "TextPart",
    "ToolCall",
    "ToolCallMessageSegment",
    "ToolCallsResult",
    "ToolSet",
    "build_tool_exchange",
    "build_tool_set",
    "planner_output_items",
]


def planner_output_items(response: LLMResponse) -> Tuple[ModelOutputItem, ...]:
    """将宿主响应的正文、推理和并行调用冻结到同一逻辑轮次。"""
    names = response.tools_call_name
    args = response.tools_call_args
    ids = response.tools_call_ids
    calls: List[ContextToolCall] = []
    for index, name in enumerate(names):
        call_id = str(ids[index]) if index < len(ids) and ids[index] else "call_" + uuid.uuid4().hex
        raw = args[index] if index < len(args) else {}
        calls.append(ContextToolCall.create(
            call_id=call_id, func_name=name, args=raw, extra_content=response.tools_call_extra_content.get(call_id),
        ))
    return build_portable_output_items(
        content=response.completion_text, reasoning=response.reasoning_content, tool_calls=calls,
        logical_turn_id=response.id or uuid.uuid4().hex,
    )


def build_tool_set(specs: List[dict]) -> ToolSet:
    """工具声明转 `ToolSet`；handler 由循环统一执行，这里只承载 schema。"""
    return ToolSet(
        [
            FunctionTool(
                name=spec["name"],
                description=spec.get("description", ""),
                parameters=spec.get("parameters") or {},
            )
            for spec in specs
        ]
    )


def build_tool_exchange(
    response: LLMResponse, calls: List[Tuple[str, dict, str]], outcomes: List[dict]
) -> List[dict]:
    """把这一轮的工具往返序列化成可继续喂回模型的消息。

    结构对齐核心 agent 循环：一条 `assistant`（含 `tool_calls`，正文放在
    content）+ 若干 `tool`（按 `tool_call_id` 对应）。独立 wait 只保留有回执的
    调用前缀；reply 后的调用保留对应的未执行回执，不留孤儿调用。
    """
    assistant = AssistantMessageSegment(
        tool_calls=[
            ToolCall(
                id=call_id,
                function=ToolCall.FunctionBody(name=name, arguments=json.dumps(args, ensure_ascii=False)),
            )
            for name, args, call_id in calls[: len(outcomes)]
        ],
        content=[TextPart(text=response.completion_text)]
        if (response.completion_text or "").strip()
        else "",
    )
    tool_messages = [
        ToolCallMessageSegment(
            role="tool",
            tool_call_id=calls[index][2],
            content=outcome["content"],
        )
        for index, outcome in enumerate(outcomes)
    ]
    return ToolCallsResult(
        tool_calls_info=assistant, tool_calls_result=tool_messages
    ).to_openai_messages()
