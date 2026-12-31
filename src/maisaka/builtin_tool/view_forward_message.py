"""view_forward_message 内置工具。"""

from typing import Optional

from ....astrbot_compat.utils.forward import forward_content_of
from ...common.logger import get_logger
from ...core.tooling import ToolExecutionContext, ToolExecutionResult, ToolInvocation, ToolSpec
from ..context.message_id_alias import to_display_message_id

from .context import BuiltinToolRuntimeContext

VIEW_FORWARD_MESSAGE_TOOL = "view_forward_message"
logger = get_logger("maisaka_builtin_view_forward_message")


def get_tool_spec() -> ToolSpec:
    """获取 view_forward_message 工具声明。"""

    return ToolSpec(
        name="view_forward_message",
        description=(
            "根据 msg_id 逐层查看合并转发消息。首次调用只展开顶层；遇到嵌套转发时，"
            "使用返回内容中的 path 再次调用以继续展开。"
        ),
        parameters_schema={
            "type": "object",
            "properties": {
                "msg_id": {
                    "type": "string",
                    "description": "转发消息的 msg_id。",
                },
                "path": {
                    "type": "array",
                    "items": {"type": "integer", "minimum": 0},
                    "description": "可选的嵌套转发路径。首次查看时省略，后续使用工具返回内容中的 path 逐层展开。",
                },
            },
            "required": ["msg_id"],
        },
        provider_name="maisaka_builtin",
        provider_type="builtin",
    )


async def handle_tool(
    tool_ctx: BuiltinToolRuntimeContext,
    invocation: ToolInvocation,
    context: Optional[ToolExecutionContext] = None,
) -> ToolExecutionResult:
    """执行 view_forward_message 内置工具。"""

    del context
    target_message_id = str(invocation.arguments.get("msg_id") or "").strip()
    if not target_message_id:
        return tool_ctx.build_failure_result(
            invocation.tool_name,
            "查看转发消息工具需要提供有效的 `msg_id` 参数。",
        )

    raw_path = invocation.arguments.get("path", [])
    if not isinstance(raw_path, list) or any(
        not isinstance(component_index, int) or isinstance(component_index, bool) or component_index < 0
        for component_index in raw_path
    ):
        return tool_ctx.build_failure_result(
            invocation.tool_name,
            "查看转发消息工具的 `path` 必须是由非负整数组成的数组。",
        )
    path: list[int] = raw_path

    roots = tool_ctx.turn.batch_forwards.get(target_message_id)
    if not roots:
        return tool_ctx.build_failure_result(
            invocation.tool_name,
            f"本批未找到目标转发消息，msg_id={to_display_message_id(target_message_id)}",
        )

    logger.info(f"{tool_ctx.runtime.log_prefix} 触发转发消息浏览工具，目标消息编号={target_message_id}")
    try:
        full_content = await forward_content_of(tool_ctx.turn.event, roots, path)
    except ValueError as exc:
        return tool_ctx.build_failure_result(invocation.tool_name, str(exc))
    except Exception as exc:
        logger.exception(
            f"{tool_ctx.runtime.log_prefix} 查看转发消息时发生异常: 目标消息编号={target_message_id} 异常={exc}"
        )
        return tool_ctx.build_failure_result(
            invocation.tool_name,
            "查看转发消息完整内容时发生异常。",
        )

    if not full_content:
        return tool_ctx.build_failure_result(
            invocation.tool_name,
            f"转发消息内容为空，msg_id={to_display_message_id(target_message_id)}",
        )

    return tool_ctx.build_success_result(
        invocation.tool_name,
        full_content,
        structured_content={
            "msg_id": target_message_id,
            "message_type": "forward",
            "path": path,
            "full_content": full_content,
        },
    )
