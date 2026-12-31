"""reply 工具适配与共用回复执行服务。"""

from typing import Any, Dict, Optional, Tuple
import json

from ...common.llm_json import parse_llm_json
from ...common.logger import get_logger
from ...config import config as config_module
from ...core.tooling import ToolAvailabilityContext, ToolExecutionContext, ToolExecutionResult, ToolInvocation, ToolSpec
from ..context.message_id_alias import to_display_message_id
from ..scenes.factory import get_scene

from .context import BuiltinToolRuntimeContext
from .wait import resolve_wait_seconds

logger = get_logger("maisaka_builtin_reply")
REPLY_TOOL = "reply"


def _normalize_reply_arguments(raw_arguments: Dict[str, Any]) -> Tuple[Dict[str, Any], str]:
    """兼容模型把 reply 参数重复包裹在 arguments 字段中的情况。"""

    if set(raw_arguments) != {"arguments"}:
        return raw_arguments, ""

    wrapped_arguments = raw_arguments["arguments"]
    if not isinstance(wrapped_arguments, str):
        return raw_arguments, (
            "reply 工具参数结构错误：顶层 `arguments` 应为包含 reply 参数的 JSON 字符串，"
            f"实际类型为 {type(wrapped_arguments).__name__}。"
        )

    try:
        parsed_arguments = parse_llm_json(wrapped_arguments)
    except json.JSONDecodeError as exc:
        return raw_arguments, f"reply 工具参数结构错误：顶层 `arguments` 不是有效的 JSON 对象：{exc.msg}。"

    if not isinstance(parsed_arguments, dict):
        return raw_arguments, (
            "reply 工具参数结构错误：顶层 `arguments` 必须解析为 JSON 对象，"
            f"实际解析结果为 {type(parsed_arguments).__name__}。"
        )

    return parsed_arguments, ""


def get_tool_spec(context: Optional[ToolAvailabilityContext] = None) -> ToolSpec:
    """获取 reply 工具声明。"""

    properties: Dict[str, Any] = {
        "after_reply": {
            "type": "string",
            "enum": ["continue", "wait"],
            "default": "wait",
            "description": "回复发送成功后的行为：continue 继续思考和调用工具；wait（默认）暂停，未填 wait_seconds 则结束本轮，填写 wait_seconds 则定时再判断。请把 reply 放在同批工具的最后；后续工具需要在发送成功后重新选择。",
        },
        "wait_seconds": {
            "type": "integer",
            "minimum": 0,
            "description": "可选。after_reply=wait 时最多等待的秒数，到期后即使没有新消息也会继续思考。不填表示结束本轮。",
        },
        "msg_id": {
            "type": "string",
            "description": "可选。要回复的真实聊天消息 msg_id；省略或留空表示向当前会话主动发言。内部任务编号也按无目标发言处理。",
        },
        "chat_anlyze": {
            "type": "string",
            "minLength": 1,
            "description": (
                "用一段精炼的话描述当前对话局面与查到的关键事实：如同转述一样梳理上文核心逻辑，"
                "提炼通过搜索或工具查证到的关键事实结论，不写入长段原文时间戳或者具体的消息ID。"
                "不要原文引用，不评价回复价值、不写回复原因、不构想或指导如何回复。"
            ),
        },
        "reply_style": {
            "type": "string",
            "description": "控制本次回复的篇幅和表达方式，当其他人回复都偏短时使用正常回复或者简短表达。当需要解释说明复杂问题时使用长回复，其他情况视情况决定。",
            "enum": ["简短表达", "正常回复", "长回复"],
        },
    }
    if config_module.global_config.expression.use_vector_expression:
        properties["expression_intent"] = {
            "type": "object",
            "description": (
                "可选。给 replyer 表达方式选择使用的结构化意图，不是回复正文。"
                "当这次回复需要特定语气、场景或话术时填写，避免表达选择只按关键词匹配。"
            ),
            "properties": {
                "focus": {
                    "type": "string",
                    "description": "本次表达主要应该贴合的目标消息、片段或话题。",
                },
                "reply_act": {
                    "type": "string",
                    "description": "这次回复要完成的动作，例如澄清、安抚、调侃、追问、解释边界。",
                },
                "scene": {
                    "type": "string",
                    "description": "当前表达场景，例如技术排查、截图分享、撒娇玩笑、价格询问。",
                },
                "tone": {
                    "type": "string",
                    "description": "期望语气，例如轻松、可靠、吐槽、委婉、简短肯定。",
                },
                "prefer": {
                    "type": "array",
                    "description": "优先考虑的表达类型或话术倾向。",
                    "items": {"type": "string"},
                },
                "avoid": {
                    "type": "array",
                    "description": "需要避免的表达类型、误判方向或不该注入的具体结论。",
                    "items": {"type": "string"},
                },
            },
        }
    properties["attach_pic"] = {
        "type": "array",
        "description": (
            "可选。随本次回复附加一张或多张上下文图片。每项使用 msg_id + index，"
            "或使用 media_index=tool_result:<call_id>:<item_index> 指向工具返回媒体。"
        ),
        "items": {
            "type": "object",
            "properties": {
                "msg_id": {
                    "type": "string",
                    "description": "图片所在的消息编号。",
                    "default": "",
                },
                "media_index": {
                    "type": "string",
                    "description": "工具返回媒体索引，例如 tool_result:call_x:1；与 msg_id 二选一。",
                    "default": "",
                },
                "index": {
                    "type": "integer",
                    "description": "同一消息中的图片序号，从 0 开始。",
                    "default": 0,
                },
            },
        },
        "default": [],
    }
    properties["attach_emoji"] = {
        "description": "可选。在文字后发送一张表情包。可引用上下文表情，或按情绪、画面内容匹配。省略表示不发送表情包。",
        "anyOf": [
            {
                "type": "object",
                "description": "只填一项就按该项匹配，两项都填就合并分数。",
                "properties": {
                    "emotion": {"type": "string", "minLength": 1, "description": "想表达的情绪或语气。"},
                    "content": {"type": "string", "minLength": 1, "description": "期望图中出现的人物、物体、动作或文字。"},
                },
                "minProperties": 1,
                "additionalProperties": False,
            },
            {"type": "string", "minLength": 1, "description": "想表达的情绪或意图，例如轻松地自嘲。"},
            {
                "type": "object",
                "properties": {
                    "msg_id": {"type": "string", "minLength": 1, "description": "含表情包的上下文消息编号。"},
                    "index": {"type": "integer", "minimum": 0, "description": "原消息中的图片序号，从 0 开始。"},
                },
                "required": ["msg_id"],
                "additionalProperties": False,
            },
        ],
    }
    if context is not None and context.is_group_chat is not None and get_scene(context.is_group_chat).allow_reply_at:
        properties["attach_at"] = {
            "type": "array",
            "description": "可选。随本次回复 at 一个或多个目标消息的发送者，填写目标 msg_id。",
            "items": {"type": "string"},
            "default": [],
        }

    return ToolSpec(
        name="reply",
        description="根据当前思考生成并发送可见回复；可以使用参数附加回复内容。",
        parameters_schema={
            "type": "object",
            "properties": properties,
            "required": ["chat_anlyze"],
        },
        provider_name="maisaka_builtin",
        provider_type="builtin",
    )


async def handle_tool(
    tool_ctx: BuiltinToolRuntimeContext,
    invocation: ToolInvocation,
    context: Optional[ToolExecutionContext] = None,
) -> ToolExecutionResult:
    """执行 reply 内置工具。"""

    raw_invocation_arguments = dict(invocation.arguments or {})
    invocation_arguments, argument_structure_error = _normalize_reply_arguments(raw_invocation_arguments)
    if argument_structure_error:
        return tool_ctx.build_failure_result(invocation.tool_name, argument_structure_error)
    if invocation_arguments != raw_invocation_arguments:
        logger.warning(
            f"{tool_ctx.runtime.log_prefix} 检测到 reply 工具参数被重复包裹，已自动解包: "
            f"调用编号={invocation.call_id}"
        )
    after_reply = invocation_arguments.get("after_reply", "wait")
    if after_reply not in ("continue", "wait"):
        return tool_ctx.build_failure_result("reply", "after_reply 必须为 continue 或 wait。")
    if "seconds" in invocation_arguments:
        return tool_ctx.build_failure_result("reply", "reply 请使用 wait_seconds 指定等待秒数。")
    if "wait_until" in invocation_arguments:
        return tool_ctx.build_failure_result("reply", "不支持 wait_until，请使用 wait_seconds 指定等待秒数。")
    try:
        wait_seconds = resolve_wait_seconds(invocation_arguments, seconds_key="wait_seconds")
    except ValueError as exc:
        return tool_ctx.build_failure_result("reply", str(exc))
    if after_reply == "continue" and wait_seconds is not None:
        return tool_ctx.build_failure_result("reply", "after_reply=continue 时不能填写等待时间。")
    if type(invocation_arguments.get("attach_emoji")) is int and invocation_arguments["attach_emoji"] == 0:
        invocation_arguments.pop("attach_emoji")
    chat_anlyze = invocation_arguments.get("chat_anlyze")
    if not isinstance(chat_anlyze, str) or not chat_anlyze.strip():
        return tool_ctx.build_failure_result(
            "reply",
            "reply 工具必须提供非空字符串 `chat_anlyze`，请精炼转述当前对话局面与查证到的关键事实后重新调用。",
        )
    invocation_arguments["chat_anlyze"] = chat_anlyze.strip()
    target_message_id = str(invocation_arguments.get("msg_id") or "").strip()
    if invocation_arguments.get("attach_at") and not config_module.global_config.chat.enable_reply_at:
        return tool_ctx.build_failure_result("reply", "回复时 @ 用户已关闭，不能使用 attach_at。")
    target_message_id = tool_ctx.turn.message_id_aliases.get(target_message_id, target_message_id)
    if target_message_id and target_message_id not in tool_ctx.turn.batch_message_ids:
        return tool_ctx.build_failure_result(
            "reply",
            f"未找到要回复的目标消息，msg_id={to_display_message_id(target_message_id)}",
        )
    intent = (
        invocation_arguments.get("expression_intent") if config_module.global_config.expression.use_vector_expression else None
    )
    if intent is not None and not isinstance(intent, dict):
        return tool_ctx.build_failure_result("reply", "expression_intent 必须是对象。")
    try:
        resolved = await tool_ctx.resolve_reply_attachments(invocation_arguments)
    except ValueError as exc:
        return tool_ctx.build_failure_result("reply", str(exc))
    emoji_path, emoji_hash = resolved.emoji or ("", "")
    tool_ctx.turn.accept_reply(
        expression_intent=intent,
        message_id=target_message_id,
        reference=invocation_arguments["chat_anlyze"],
        style=str(invocation_arguments.get("reply_style") or "").strip(),
        after_reply=after_reply,
        wait_seconds=wait_seconds,
        mentions=tuple((item.target_user_id, item.target_user_nickname or "") for item in resolved.mentions),
        pic_refs=tuple(resolved.images),
        emoji_path=emoji_path,
        emoji_hash=emoji_hash,
    )
    tool_ctx.turn.note(f"回复意向已记录（{after_reply}）。")
    result = tool_ctx.build_success_result("reply", "回复已安排，正文由主流程生成。")
    result.metadata["after_reply"] = after_reply
    if after_reply == "wait":
        result.metadata["wait_seconds"] = wait_seconds
    return result
