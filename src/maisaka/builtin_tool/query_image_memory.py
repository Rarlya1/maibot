"""query_image_memory 内置工具。"""

from __future__ import annotations

from typing import Optional

from ...A_memorix.core.image.component_paths import build_chat_external_ref
from ...core.tooling import ToolExecutionContext, ToolExecutionResult, ToolInvocation, ToolSpec

from .context import BuiltinToolRuntimeContext


QUERY_IMAGE_MEMORY_TOOL = "query_image_memory"


def get_tool_spec(*, enabled: bool = True) -> ToolSpec:
    return ToolSpec(
        name="query_image_memory",
        description="查询当前聊天中关于某张图片的记忆。",
        parameters_schema={
            "type": "object",
            "properties": {
                "message_id": {"type": "string", "description": "包含目标图片的消息 ID。"},
                "component_path": {"type": "string", "description": "从当前消息的 component_path 列表原样选取，不是图片序号。"},
                "limit": {"type": "integer", "minimum": 1, "maximum": 20, "default": 8},
            },
            "required": ["message_id", "component_path"],
        },
        provider_name="maisaka_builtin",
        provider_type="builtin",
        enabled=enabled,
    )


async def handle_tool(
    tool_ctx: BuiltinToolRuntimeContext,
    invocation: ToolInvocation,
    context: Optional[ToolExecutionContext] = None,
) -> ToolExecutionResult:
    del context
    runtime = tool_ctx.runtime
    session_id = str(runtime.session_id or "").strip()
    requested_message_id = str(invocation.arguments.get("message_id") or "").strip()
    requested_path = str(invocation.arguments.get("component_path") or "").strip()
    if not requested_message_id:
        return tool_ctx.build_failure_result(
            invocation.tool_name,
            "查询图片记忆工具需要提供有效的 `message_id` 参数。",
        )
    if not requested_path:
        return tool_ctx.build_failure_result(
            invocation.tool_name,
            "查询图片记忆工具需要提供有效的 `component_path` 参数。",
        )
    try:
        limit = max(1, min(20, int(invocation.arguments.get("limit") or 8)))
    except (TypeError, ValueError):
        limit = 8

    if not tool_ctx.turn.plugin.image_memory_enabled:
        return tool_ctx.build_failure_result(invocation.tool_name, "本插件未接入图片认知存储，无法检索图片记忆。")
    if not tool_ctx.turn.plugin.memory_scope.allowed(session_id, tool_ctx.turn.user_id):
        return tool_ctx.build_failure_result(invocation.tool_name, "当前会话未开启记忆。")
    memory_service = tool_ctx.turn.plugin.memory_service
    external_ref = build_chat_external_ref(
        chat_id=session_id,
        message_id=requested_message_id,
        component_path=requested_path,
    )
    result = await memory_service.image_memory(
        action="search",
        current_external_ref=external_ref,
        chat_id=session_id,
        session_id=session_id,
        candidate_limit=limit,
    )
    if not result.get("success", True) and result.get("error"):
        return tool_ctx.build_failure_result(invocation.tool_name, str(result["error"]), structured_content=result)

    lines: list[str] = []
    for index, hit in enumerate(result.get("hits") or [], start=1):
        kind = "同一图片" if hit.get("match_kind") == "exact_hash" else "相似图片"
        lines.append(f"{index}. {kind}，相似度 {float(hit.get('similarity') or 0.0):.3f}")
        for observation in hit.get("observations") or []:
            text = str(observation.get("text") or "").strip()
            if text:
                lines.append(f"   图片认知：{text}")
        for memory in hit.get("related_memories") or []:
            text = str(memory.get("content") or "").strip()
            if text:
                lines.append(f"   关联记忆：{text}")
    content = "\n".join(lines) if lines else "没有找到同图或达到阈值的相似图片记录。"
    return tool_ctx.build_success_result(invocation.tool_name, content, structured_content=result)
