"""把当前会话的 MaiSaka 工具声明、执行结果接到 AstrBot Planner。"""

from astrbot.api.event import AstrMessageEvent
from astrbot.core.agent.tool import FunctionTool
from datetime import datetime
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Set, Tuple
import uuid

from ...src.config.config import parse_session_id
from ...src.core.tooling import (
    ToolAvailabilityContext,
    ToolContentItem,
    ToolExecutionContext,
    ToolExecutionResult,
    ToolInvocation,
)
from ...src.maisaka.builtin_tool import (
    BUILTIN_TOOL_ENTRIES, build_builtin_tool_handlers, get_all_builtin_tool_specs, get_builtin_tools,
)
from ...src.maisaka.builtin_tool.context import BuiltinToolRuntimeContext
from ...src.maisaka.builtin_tool.provider import MaisakaBuiltinToolProvider
from ...src.maisaka.builtin_tool.query_image_memory import QUERY_IMAGE_MEMORY_TOOL
from ...src.maisaka.builtin_tool.query_memory import QUERY_MEMORY_TOOL
from ...src.maisaka.builtin_tool.query_person_profile import QUERY_PROFILE_TOOL
from ...src.maisaka.builtin_tool.read_tool_result import READ_TOOL_RESULT_TOOL_NAME
from ...src.maisaka.builtin_tool.reply import REPLY_TOOL
from ...src.maisaka.builtin_tool.tool_search import TOOL_SEARCH_TOOL
from ...src.maisaka.builtin_tool.view_forward_message import VIEW_FORWARD_MESSAGE_TOOL
from ...src.maisaka.context.image_attachment import ContextImage
from ...src.maisaka.context.message_id_alias import build_alias_map, expand_message_id_aliases
from ...src.maisaka.lightweight import build_lightweight_tools
from ...src.maisaka.runtime import DeferredToolRuntime
from ..event.message_adapter import is_image_component
from . import astrbot_tools

if TYPE_CHECKING:
    from ...main import MaiBot
    from ...src.maisaka.scenes.prompting import ChatPromptProfile

BUILTIN_NAMES = {entry.name for entry in BUILTIN_TOOL_ENTRIES}


def build_specs(
    memory_enabled: bool,
    profile_enabled: bool,
    passive_replyer: bool = False,
    image_memory_enabled: bool = False,
    condense_enabled: bool = False,
    is_group_chat: Optional[bool] = None,
    search_enabled: bool = False,
    lightweight_deferred: Optional[Dict[str, dict]] = None,
) -> List[dict]:
    """宿主按会话开放记忆、原文回查和工具发现；被动模式不声明 reply。"""
    context = ToolAvailabilityContext(is_group_chat=is_group_chat)
    enabled = {
        "schedule": False,
        QUERY_MEMORY_TOOL: memory_enabled,
        QUERY_IMAGE_MEMORY_TOOL: memory_enabled and image_memory_enabled,
        QUERY_PROFILE_TOOL: memory_enabled and profile_enabled,
        READ_TOOL_RESULT_TOOL_NAME: memory_enabled or condense_enabled,
        TOOL_SEARCH_TOOL: search_enabled,
    }
    specs = []
    if lightweight_deferred is None:
        definitions = get_builtin_tools(context, passive_replyer=passive_replyer)
    else:
        lightweight_deferred.pop(VIEW_FORWARD_MESSAGE_TOOL)
        enabled["schedule"] = lightweight_deferred.pop("future_task", None) is not None
        builtin_specs = []
        for spec in get_all_builtin_tool_specs(context):
            if not enabled.get(spec.name, True):
                continue
            if spec.name == READ_TOOL_RESULT_TOOL_NAME:
                definition = spec.to_llm_definition()
                definition["parameters"] = definition.pop("parameters_schema")
                lightweight_deferred[spec.name] = definition
            else:
                builtin_specs.append(spec)
        definitions = build_lightweight_tools(builtin_specs)
    for definition in definitions:
        if enabled.get(definition["name"], True):
            definition["parameters"] = definition.pop("parameters_schema")
            specs.append(definition)
    return specs


class PlannerTurn:
    """一轮 planner 的运行时状态，工具写、循环读。"""

    MAX_NOTES = 40

    def __init__(
        self,
        *,
        plugin: Optional["MaiBot"],
        session_id: str,
        user_id: str,
        tool_specs: List[dict],
        passive_replyer: bool,
        lightweight_private: bool = False,
        enable_visual_message: bool = False,
        deferred_specs: Optional[Dict[str, dict]] = None,
        event: Optional[AstrMessageEvent] = None,
        host_tools: Optional[Dict[str, FunctionTool]] = None,
        logical_turn_id: Optional[str] = None,
    ) -> None:
        self.logical_turn_id = logical_turn_id or uuid.uuid4().hex
        self.notes: List[str] = []
        self.plugin = plugin
        self.session_id = session_id
        self.user_id = user_id
        # AstrBot 工具的 handler 需要真实事件才能解析会话作用域
        self.event = event
        self.tool_media: Dict[str, str] = {}
        self.tool_media_messages: List[Any] = []
        self.tool_execution_results: Dict[str, ToolExecutionResult] = {}
        self.image_hashes: Dict[str, List[str]] = {}
        self.image_paths: Dict[str, List[str]] = {}
        # 本轮可回复的消息编号，`reply` 据此校验 `msg_id`。对齐上游
        # `find_source_message_by_id()` 的口径：目标在工具执行时就地按当前
        # 历史解析，所以每批重设，中断并入新消息后旧值不会误判成不存在。
        self.history_targets: Dict[str, dict] = {}
        self.batch_message_ids: Set[str] = set()
        self.message_id_aliases: Dict[str, str] = {}
        # 本批 `msg_id → (发送者 ID, 显示名)`，供 `attach_at` 解析 @ 对象
        self.batch_senders: Dict[str, Tuple[str, str]] = {}
        # 本批 `msg_id → 原始图片序列`，供 `attach_pic` 按序号取图
        self.batch_images: Dict[str, List[ContextImage]] = {}
        self.batch_forwards: Dict[str, List] = {}
        self.persona: str
        self.scene_prompts: "ChatPromptProfile"
        self.passive_replyer = passive_replyer
        self.lightweight_private = lightweight_private
        self.enable_visual_message = enable_visual_message
        # `名字 → FunctionTool`，执行 deferred 工具时按名取用
        self.host_tools = dict(host_tools or {})
        # 模型最近一次输出的正文，被动回复器用它当回复指引
        self.last_content = ""
        # 回复意向：只有最后的终局结果作数，同批后续工具被取消时沿用已记录的
        self.reply: dict | None = None
        self.paused = False
        self.chat_history: List[dict] = []
        self.previous_context_timestamp: Optional[datetime] = None
        self.conversation_id = ""
        self.history_source: List[dict] = []
        self.selected_history_indices: Set[int] = set()
        # Planner 的完整工具往返和正文模型当次可见的结果分开保存。
        self.tool_records: List[dict] = []
        self.reply_tool_results: List[Tuple[str, str]] = []
        # 思考循环中途并入本轮的 entry：已从会话待处理缓存取出，必须随决策落库
        self.merged_entries: List[dict] = []
        # 独立 `wait` 请求的等待秒数：循环退出后由决策层真阻塞这么久，
        # 等到点或被新消息唤醒。`reply` 的 `after_reply=wait` 不走这里，
        # 原因见 `_decision_of`。
        self.wait_seconds: Optional[int] = None

        self.runtime = PlannerToolRuntime(self, tool_specs, deferred_specs)

    def set_batch(self, entries: List[dict]) -> None:
        """记下本批消息编号，供 `reply` 校验 `msg_id`。"""
        entries = [*self.history_targets.values(), *entries]
        self.batch_message_ids = {
            str(item.get("message_id") or "") for item in entries
        } - {""}
        self.message_id_aliases = build_alias_map(item.get("message_id") for item in reversed(entries))
        for mid in self.batch_message_ids & self.message_id_aliases.keys():
            del self.message_id_aliases[mid]
        # `attach_at` 按 `msg_id` 回查发送者，与 `msg_id` 校验同一份批次口径：
        # 上游 `_resolve_at_attachment()` 也只认当前历史里真实存在的消息。
        self.batch_senders = {
            str(item["message_id"]): (
                str(item.get("sender_id") or ""),
                str(item.get("sender") or ""),
            )
            for item in entries
            if item.get("message_id") and item.get("sender_id")
        }
        # `attach_pic` 按 `msg_id + index` 回查图片，上游
        # `resolve_context_image()` 同样回到上下文消息的组件链里取。
        self.image_hashes = {str(item["message_id"]): item["image_hashes"] for item in entries if item.get("image_hashes")}
        self.image_paths = {
            str(item["message_id"]): item["image_paths"] for item in entries if item.get("image_paths")
        }
        self.batch_forwards = {
            str(item["message_id"]): item["forward_roots"] for item in entries if item.get("forward_roots")
        }
        self.batch_images = {}
        for item in entries:
            if not item.get("message_id"):
                continue
            source_id = str(item["message_id"])
            images = [
                ContextImage(reference=str(image.url or image.file or ""))
                for image in item.get("components") or [] if is_image_component(image)
            ]
            if not images and source_id in self.history_targets:
                images = [ContextImage(binary_hash=digest) for digest in self.image_hashes.get(source_id, [])]
            self.batch_images[source_id] = images

    def note(self, text: str) -> None:
        text = (text or "").strip()
        if not text:
            return
        self.notes.append(text)
        if len(self.notes) > self.MAX_NOTES:
            del self.notes[: len(self.notes) - self.MAX_NOTES]

    def accept_reply(
        self,
        *,
        message_id: str,
        reference: str,
        style: str,
        after_reply: str,
        wait_seconds: int | None,
        mentions: Tuple[Tuple[str, str], ...] = (),
        pic_refs: Tuple[str, ...] = (),
        emoji_path: str = "",
        emoji_hash: str = "",
        expression_intent: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.reply = {
            "expression_intent": expression_intent,
            "message_id": message_id,
            "reference": reference,
            "style": style,
            "after_reply": after_reply,
            # None 表示模型没填等待秒数：上游此时按「结束本轮」处理，
            # 连续等待计数只归零不加一，见 `_execute_tool_calls()`。
            "wait_seconds": None if wait_seconds is None else max(0, wait_seconds),
            # `attach_at` 解析出的 `(user_id, 显示名)`，装饰阶段拼成 @ 前缀。
            "mentions": mentions,
            # `attach_pic` 解析出的图片引用，在正文之后逐张发送。
            "pic_refs": pic_refs,
            # `attach_emoji` 选定的表情包文件路径，在图片之后独立发送。
            "emoji_path": emoji_path,
            "emoji_hash": emoji_hash,
            "notes": tuple(self.notes),
        }


class PlannerToolRuntime(DeferredToolRuntime):
    """一次 planner 循环可用的工具执行器。

    工具本身不持有会话状态，全部从 `PlannerTurn` 取；这样超时、中断只影响
    本轮的 `PlannerTurn`，不会污染下一条消息的判断。
    """

    def __init__(
        self, turn: "PlannerTurn", tool_specs: List[dict], deferred_specs: Optional[Dict[str, dict]],
    ) -> None:
        super().__init__(tool_specs, deferred_specs)
        self.turn = turn
        self.tool_ctx = BuiltinToolRuntimeContext(self)
        self.provider = MaisakaBuiltinToolProvider(build_builtin_tool_handlers(self.tool_ctx))
        self.session_id = turn.session_id
        self.log_prefix = f"[{self.session_id}]"
        platform, item_id, rule_type = parse_session_id(self.session_id)
        self.chat_stream = ToolExecutionContext(
            session_id=self.session_id, platform=platform if rule_type else "", user_id=turn.user_id,
            group_id=item_id if rule_type == "group" else "", is_group_chat=rule_type == "group",
        )
        self.pending_effects: List[Tuple[ToolInvocation, ToolExecutionResult]] = []

    def spec_of(self, name: str) -> dict | None:
        # 轻量私聊仅执行常驻工具和已加载的定义；普通模式也可按目录里的准确名称调用。
        if self.turn.lightweight_private or name in self.active_specs:
            return self.active_specs.get(name)
        if spec := self.deferred_tool_specs_by_name.get(name):
            return {"name": spec.name, "description": spec.description, "parameters": spec.parameters_schema}
        return None

    async def execute(self, name: str, args: dict, call_id: str = "") -> dict:
        """执行一次工具调用，返回 `{content, pause, after_reply}`。

        `pause` 为真表示本轮思考应当结束，只用于「结束本轮」这一语义本身：
        不带时间的 `wait`、带时间的 `wait`，以及 `reply` 的 after_reply=wait。
        `after_reply` 区分回复后续判和等待。独立 `wait` 也用该字段标记定时等待。

        参数写错一律回失败回执且 `pause` 为假，对齐上游 `build_failure_result()`
        不设 `pause_execution` 的口径：失败回执喂回模型后本轮继续，模型当轮就能
        改正重试。若把失败也当成暂停，模型一次笔误就白丢一轮。
        """
        spec = self.spec_of(name)
        if spec is None:
            return {
                "content": f"没有名为 {name} 的工具可用，请改用可用工具或直接结束本轮。",
                "pause": False, "success": False,
                "after_reply": "",
            }
        if self.turn.lightweight_private and name in BUILTIN_NAMES:
            schema = spec["parameters"]
            if args.keys() - schema["properties"].keys() or set(schema.get("required", [])) - args.keys():
                return {"content": f"轻量私聊中请按 {name} 的声明提供参数。", "pause": False, "success": False}
        if name in BUILTIN_NAMES and (name != "schedule" or self.turn.lightweight_private):
            if self.turn.message_id_aliases and name in {QUERY_IMAGE_MEMORY_TOOL, VIEW_FORWARD_MESSAGE_TOOL}:
                args = expand_message_id_aliases(args, self.turn.message_id_aliases)
            invocation = ToolInvocation(tool_name=name, arguments=args, call_id=call_id, session_id=self.session_id)
            result = await self.provider.invoke(invocation, self.chat_stream)
            metadata = result.metadata
            if metadata.get("memory_feedback_task"):
                self.pending_effects.append((invocation, result))
            if call_id:
                self.turn.tool_execution_results[call_id] = result
            outcome = {
                "content": result.get_history_content() if result.success else result.error_message,
                "success": result.success, "pause": metadata.get("pause_execution", False), "after_reply": "",
            }
            if name == QUERY_MEMORY_TOOL:
                outcome["already_previewed"] = metadata.get("already_previewed", False)
                outcome["replyer_memory_reference"] = metadata.get("replyer_memory_reference", "")
            if name == REPLY_TOOL and result.success:
                outcome.update(after_reply=metadata["after_reply"], pause=metadata["after_reply"] == "wait")
                if outcome["pause"]:
                    outcome["wait_seconds"] = metadata["wait_seconds"]
            elif "wait_seconds" in metadata:
                outcome.update(after_reply="wait", wait_seconds=metadata["wait_seconds"])
            for key in ("matched_tool_names", "newly_discovered_tool_names"):
                if key in metadata:
                    outcome[key] = metadata[key]
            return outcome
        if name in self.turn.host_tools:
            media_items: List[ToolContentItem] = []
            content = await astrbot_tools.execute(
                self.turn.host_tools[name], self.turn.event, args, self.turn.plugin.context,
                call_id=call_id, media=self.turn.tool_media, content_items=media_items,
            )
            success = not content.startswith("error:")
            if call_id and media_items:
                self.turn.tool_execution_results[call_id] = ToolExecutionResult(
                    tool_name=name,
                    success=success,
                    content=content,
                    content_items=media_items,
                )
            return {"content": content, "pause": False, "after_reply": "", "success": success}
        return {"content": f"工具 {name} 未实现。", "pause": False, "after_reply": "", "success": False}
