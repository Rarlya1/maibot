"""为当前真实聊天创建、查看和管理持久化单次日程。"""

from datetime import datetime, timedelta
from typing import Any, Dict, Optional
from zoneinfo import ZoneInfo
import json

from ....astrbot_compat.core import astrbot_tools
from ...core.tooling import ToolExecutionContext, ToolExecutionResult, ToolInvocation, ToolSpec

from .context import BuiltinToolRuntimeContext


def get_tool_spec() -> ToolSpec:
    return ToolSpec(
        name="schedule", provider_name="maisaka_builtin", provider_type="builtin",
        description="创建，查询或者修改日程，日程可以在定时唤起提醒，当需要在特定时间点做事时使用。"
        "新增必须填写 text 和未来时间：delay_seconds 或 ISO 8601 due_at 二选一。"
        "修改前先查询真实 todo_id；update 省略时间保留计划。创建日程只登记任务。完成或取消后，宿主移除任务，不保留已完成历史。",
        parameters_schema={
            "type": "object", "additionalProperties": False, "required": ["action"],
            "properties": {
                "action": {"type": "string", "enum": ["add", "list", "update", "cancel", "complete"]},
                "text": {"type": "string", "minLength": 1, "maxLength": 200, "description": "到期要执行的任务"},
                "delay_seconds": {"type": "number", "exclusiveMinimum": 0, "description": "从现在起多少秒后唤醒"},
                "due_at": {"type": "string", "description": "未来 ISO 8601 时间，建议携带时区，如 2026-11-14T09:00:00+08:00"},
                "todo_id": {"type": "string", "minLength": 1, "description": "查询返回的真实日程 id"},
            },
            "not": {"required": ["delay_seconds", "due_at"]},
        },
    )


async def handle_tool(
    tool_ctx: BuiltinToolRuntimeContext, invocation: ToolInvocation, context: Optional[ToolExecutionContext] = None,
) -> ToolExecutionResult:
    session_id = context.session_id if context is not None else tool_ctx.runtime.session_id
    args = invocation.arguments
    action = args["action"]
    if action not in {"add", "list", "update", "cancel", "complete"}:
        return tool_ctx.build_failure_result("schedule", "未知日程操作")
    if action in {"update", "cancel", "complete"} and not args.get("todo_id"):
        return tool_ctx.build_failure_result("schedule", "请先查询并填写真实 todo_id")
    command: Dict[str, Any]
    turn = tool_ctx.turn
    manager = turn.plugin.context.cron_manager
    if action != "add":
        jobs = {
            job.job_id: job for job in await manager.list_jobs()
            if job.run_once and job.payload and job.payload.get("session") == session_id
            and job.payload.get("sender_id") == turn.event.get_sender_id() and job.name == "MaiBot 单次日程"
        }
        if action == "list":
            items = [{"todo_id": key, "text": job.payload["note"], "due_at": job.payload["run_at"]}
                     for key, job in jobs.items()]
            return tool_ctx.build_success_result("schedule", json.dumps(items, ensure_ascii=False), structured_content=items)
        if args.get("todo_id") not in jobs:
            return tool_ctx.build_failure_result("schedule", "请先查询并填写当前私聊的真实 todo_id")
        command = {"action": "edit" if action == "update" else "delete", "job_id": args["todo_id"]}
    else:
        command = {"action": "create", "name": "MaiBot 单次日程", "run_once": True}
    if action in {"add", "update"}:
        if "delay_seconds" in args and "due_at" in args:
            return tool_ctx.build_failure_result("schedule", "delay_seconds 和 due_at 不能同时填写")
        if action == "add" and ("text" not in args or not any(k in args for k in ("delay_seconds", "due_at"))):
            return tool_ctx.build_failure_result("schedule", "新增日程必须填写任务内容和触发时间")
        if "due_at" in args and not isinstance(args["due_at"], str):
            return tool_ctx.build_failure_result("schedule", "due_at 必须为未来 ISO 8601 时间")
        if "text" in args:
            if not isinstance(args["text"], str) or not 1 <= len(args["text"].strip()) <= 200:
                return tool_ctx.build_failure_result("schedule", "日程内容应为 1 到 200 个字符")
            command["note"] = args["text"].strip()
        now = datetime.now().astimezone()
        if "delay_seconds" in args:
            seconds = args["delay_seconds"]
            if isinstance(seconds, bool) or not isinstance(seconds, (float, int)) or seconds <= 0:
                return tool_ctx.build_failure_result("schedule", "delay_seconds 必须是正数")
            command["run_at"] = (now + timedelta(seconds=seconds)).isoformat()
        elif "due_at" in args:
            try:
                due_at = datetime.fromisoformat(args["due_at"])
            except ValueError:
                return tool_ctx.build_failure_result("schedule", "due_at 必须为未来 ISO 8601 时间")
            if due_at.tzinfo is None:
                timezone = turn.plugin.context.get_config(umo=session_id).get("timezone")
                due_at = due_at.replace(tzinfo=ZoneInfo(timezone)) if timezone else due_at.astimezone()
            command["run_at"] = due_at.isoformat()
        if "run_at" in command and datetime.fromisoformat(command["run_at"]) <= now:
            return tool_ctx.build_failure_result("schedule", "日程时间必须在未来")
    content = await astrbot_tools.execute(turn.host_tools["future_task"], turn.event, command, turn.plugin.context)
    if content.startswith("error:"):
        return tool_ctx.build_failure_result("schedule", content)
    return tool_ctx.build_success_result("schedule", content)
