"""wait 内置工具。"""

from typing import Any, Dict, Optional

from ...core.tooling import ToolExecutionContext, ToolExecutionResult, ToolInvocation, ToolSpec

from .context import BuiltinToolRuntimeContext


WAIT_TOOL = "wait"


def resolve_wait_seconds(
    arguments: Dict[str, Any], *, seconds_key: str = "seconds",
) -> Optional[int]:
    """解析可选的等待时间；未指定时间表示结束本轮思考。"""
    if seconds_key in arguments:
        seconds = arguments[seconds_key]
        if isinstance(seconds, bool) or not isinstance(seconds, int) or seconds < 0:
            raise ValueError(f"{seconds_key} 必须是非负整数")
        return seconds
    return None


def get_tool_spec() -> ToolSpec:
    """获取 wait 工具声明。"""

    return ToolSpec(
        name="wait",
        description="暂停当前思考，不发送消息。不填 seconds 表示结束本轮，等待新消息；填写 seconds 表示定时等待，到期后即使没有新消息也会继续思考。定时等待可能被新消息提前唤醒。",
        parameters_schema={
            "type": "object",
            "properties": {
                "seconds": {
                    "type": "integer",
                    "minimum": 0,
                    "description": "等待秒数。",
                },
            },
            "additionalProperties": False,
        },
        provider_name="maisaka_builtin",
        provider_type="builtin",
    )


async def handle_tool(
    tool_ctx: BuiltinToolRuntimeContext,
    invocation: ToolInvocation,
    context: Optional[ToolExecutionContext] = None,
) -> ToolExecutionResult:
    """执行 wait 内置工具。"""

    if invocation.arguments.keys() - {"seconds"}:
        return tool_ctx.build_failure_result(invocation.tool_name, "wait 只接受可选的 seconds 参数。")
    try:
        wait_seconds = resolve_wait_seconds(invocation.arguments)
    except ValueError as exc:
        return tool_ctx.build_failure_result(invocation.tool_name, str(exc))
    if context is not None and context.is_focus:
        # Focus 的暂停作用于整个共享组，不改变单个成员的普通循环状态。
        return tool_ctx.build_success_result(
            invocation.tool_name,
            "已结束本轮思考，等待新消息。" if wait_seconds is None else f"已请求整组等待，最多 {wait_seconds} 秒。",
            metadata={"pause_execution": True, "wait_seconds": wait_seconds},
        )
    if wait_seconds is None:
        tool_ctx.turn.note("结束本轮思考，等待新消息。")
        return tool_ctx.build_success_result(
            invocation.tool_name, "已结束本轮思考，等待新消息。", metadata={"pause_execution": True},
        )
    tool_ctx.turn.note(f"进入等待，最多 {wait_seconds} 秒。")
    wait_detail = f"当前对话循环进入等待，最多 {wait_seconds} 秒；私聊新消息经防抖后唤醒，群聊按随等待进度增长的概率唤醒，到期必定继续。"
    return tool_ctx.build_success_result(
        invocation.tool_name,
        wait_detail,
        metadata={
            "pause_execution": True,
            "wait_seconds": wait_seconds,
        },
    )
