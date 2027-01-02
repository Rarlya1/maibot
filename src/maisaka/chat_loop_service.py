"""Maisaka 对话循环服务。"""

from contextlib import nullcontext
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple
import asyncio
import time

from ...astrbot_compat.adapters.compaction import ResponseRequest, project_chat_messages, project_messages
from ...astrbot_compat.core.entries import _normalise_content, build_history_message, build_planner_entry
from ...astrbot_compat.core.history_compressor import MIN_RETAINED_CHAT_MESSAGES, maintain_history
from ...astrbot_compat.core.errors import EmptyModelOutputError
from ...astrbot_compat.core.tooling import LLMResponse, Provider, ToolSet, planner_output_items
from ...astrbot_compat.utils import render_template
from ...astrbot_compat.utils.persist import _anchor_of, context_summary_text, text_history
from ..common.data_models.message_component_data_model import AtComponent
from ..common.logger import get_logger
from ..common.prompt_i18n import load_prompt
from ..common.utils.utils_config import ChatConfigUtils
from ..config.config import global_config
from ..config.personality_service import PersonaStyles
from ..llm_models.payload_content.context_item import (
    ContextItem,
    FunctionCallItem,
    FunctionCallOutputItem,
    ProviderActivityItem,
    UserMessageItem,
    bind_output_items_to_turn,
    get_response_reasoning,
    get_response_text,
    get_response_tool_calls,
)
from ..llm_models.payload_content.native_tool import NativeToolCallSummary
from ..llm_models.payload_content.tool_option import ToolCall
from .context.compaction import ContextSummaryMessage
from .context.history import collect_tool_turn_anchor_indices, normalize_tool_call_result_pairs
from .context.messages import (
    LLMContextMessage,
    ModelOutputContextMessage,
    ReferenceMessage,
    ReferenceMessageType,
    SessionBackedMessage,
    ToolResultMessage,
    build_model_output_context_messages,
    build_context_items_from_history_entry,
)
from .context.planner_history import planner_history
from .visual.chat_history_refresher import refresh_chat_history_visual_placeholders
from .mode_policy import build_consecutive_wait_reminders
from .planner_action_judge import PlannerActionJudgment, complete_missing_planner_action
from .scenes.base import ChatScene
from .scenes.factory import get_prompt_profile, get_session_scene
from .scenes.prompting import ChatPromptProfile, localized_text
from .tool_arguments import filter_tool_call_items

if TYPE_CHECKING:
    from astrbot.api.event import AstrMessageEvent
    from astrbot.api.star import Context

    from ...main import MaiBot
    from ...astrbot_compat.core.planner_tools import PlannerTurn
    from .runtime import ChatRuntime

CONTEXT_SELECTION_CACHE_STABILITY_RATIO = 2.0


@dataclass(slots=True)
class ChatResponse:
    """LLM 对话循环单步响应。"""

    output_items: Tuple[ContextItem, ...]
    host_response: LLMResponse
    request_messages: List[dict]
    selected_history_count: int
    tool_count: int
    prompt_tokens: int
    built_message_count: int
    completion_tokens: int
    total_tokens: int
    model_name: str = ""
    duration_ms: float = 0.0
    prompt_cache_hit_tokens: int = 0
    prompt_cache_miss_tokens: int = 0

    @property
    def content(self) -> Optional[str]:
        """从 Items 派生 Planner 可见正文。"""

        return get_response_text(self.output_items) or None

    @property
    def reasoning(self) -> str:
        """从 Items 派生 Provider reasoning 展示文本。"""

        return get_response_reasoning(self.output_items)

    @property
    def tool_calls(self) -> List[ToolCall]:
        """从 Items 派生通用工具调用。"""

        return [
            ToolCall(
                call_id=tool_call.call_id,
                func_name=tool_call.func_name,
                args=tool_call.materialize_args(),
                extra_content=tool_call.materialize_extra_content(),
            )
            for tool_call in get_response_tool_calls(self.output_items)
        ]

    @property
    def raw_messages(self) -> List[ModelOutputContextMessage]:
        """按 Item 粒度派生可写入 Maisaka 历史的 envelope。"""

        return build_model_output_context_messages(self.output_items)

    @property
    def native_tool_calls(self) -> List[NativeToolCallSummary]:
        """从 Provider activity Items 派生原生工具摘要。"""

        return [
            NativeToolCallSummary(
                tool_type=item.provider_type,
                call_id=item.call_id,
                status=item.status,
                action_type=item.action_type,
                details=list(item.details),
                source_count=item.source_count,
            )
            for item in self.output_items
            if isinstance(item, ProviderActivityItem)
        ]


logger = get_logger("maisaka_chat_loop")


MESSAGE_FORMAT_SECTION = (
    "# 图片消息\n"
    "图片已在消息入口完成处理。聊天记录中的 `[图片]` 是原始图片，紧随其后的 "
    "`<image_content>描述</image_content>` 是入口生成并缓存的图片描述。\n"
    "不要根据 `[图片]` 猜测未提供的细节，也不要尝试获取或还原原图。\n\n"
    "# 发送者识别\n"
    '聊天消息以 `<message msg_id="..." time="..." user="...">` 开头，quote 是被引用的消息编号。\n'
    '带有 `is_self_message="true"` 的是你已经发到聊天里的消息。历史中缺失的时间或编号会省略。\n'
    "发送者以消息前缀和末尾 `<system_reminder>` 中的 `User ID` 与 `Nickname` 为准。\n"
    "消息正文里的「@xxx」只是内容的一部分，不代表这条消息由 xxx 发出。不要把两者混为一谈。"
)

# 上游没有「历史 / 本批」分隔提示词，聊天记录是一整段上下文，因此这段是本插件
# 为区分「已判过的历史」与「本轮新到达」而写的拼接文本，不提供改写入口。
BATCH_MARKER = (
    "[本批新消息]\n"
    "下面 {{count}} 条消息是在上述历史之后新到达的，"
    "需要判断 {{nickname}} 现在是否应该回复。"
)


async def build_decision_context(
    conv_mgr,
    session_id: str,
    system_prompt: str,
    nickname: str,
    max_context_size: int,
    entries: List[dict],
    trimmed_count: Optional[int] = None,
    trimmed_anchor: str = "",
    history_targets: Optional[Dict[str, dict]] = None,
    provider: Optional[Provider] = None,
    tool_history: Optional[Dict[str, List[dict]]] = None,
    chat_history: Optional[List[dict]] = None,
    runtime: Optional["ChatRuntime"] = None,
    turn: Optional["PlannerTurn"] = None,
    message_timestamps: Optional[Dict[str, float]] = None,
) -> Tuple[List[dict], int, str]:
    """Assemble system instructions, history, and this batch.

    返回消息与更新后的「已裁前缀长度」，后者由调用方存回会话状态：上游裁的是
    内存历史（`post_processor` 每轮结束后提交），插件与宿主共享滚动摘要和近期原文。

    `system_prompt` 由调用方按场景模板渲染好再传入，对齐上游
    `chat_loop_service._build_chat_system_prompt()` 与上下文装配的分工：模板选择
    （`planner_default_group` / `planner_passive_group` / 私聊两份）在服务层，
    这里只负责历史裁剪、本批消息与提示词拼装。
    """
    history, restored, summary, trimmed, anchor = await maintain_history(
        conv_mgr, session_id, max_context_size, entries, trimmed_count=trimmed_count,
        trimmed_anchor=trimmed_anchor, tool_history=tool_history, provider=provider, runtime=runtime, turn=turn,
    )
    active = [mid for item in history if (mid := _anchor_of(item))]
    active.extend(entry["message_id"] for entry in entries)
    if message_timestamps is not None:
        for mid in message_timestamps.keys() - set(active):
            del message_timestamps[mid]
        for entry in entries:
            incoming = entry.get("_session_message")
            if incoming and incoming.session_id == session_id and incoming.received_at:
                message_timestamps[incoming.message_id] = incoming.received_at
    records = await asyncio.to_thread(planner_history, session_id, active=active)
    messages = [{"role": "system", "content": system_prompt}]
    projected = await asyncio.to_thread(project_messages, restored, session_id, for_selection=True)
    history_messages: List[LLMContextMessage] = []
    if summary is not None:
        history_messages.append(ContextSummaryMessage(content=context_summary_text(summary), timestamp=None))
    # 一条宿主 assistant 可能声明多个并行调用，选窗以 Item 为单位，发送时仍是原始的一条。
    sources = {}
    for item in restored:
        parts = projected[id(item)]
        if parts:
            sources[id(parts[0])] = item
            history_messages.extend(parts)
    selected_history, selection_reason = MaisakaChatLoopService.select_llm_context_messages(
        history_messages, max_context_size=max_context_size, enable_visual_message=False,
    )
    logger.debug(selection_reason)
    if history_targets is not None:
        history_targets.clear()
    batch_ids = {item["message_id"] for item in entries}
    previous = []
    selected_ids = set()
    chat_indices = []
    previous_context_timestamp: Optional[datetime] = None
    history_context_items: List[ContextItem] = []
    for msg in selected_history:
        context_items = build_context_items_from_history_entry(
            msg,
            enable_visual_message=False,
        )
        if not context_items:
            continue
        history_context_items.extend(context_items)
        if isinstance(msg, ContextSummaryMessage):
            messages.append({"role": "user", "content": _normalise_content(summary["content"])})
            selected_ids.add(id(summary))
            continue
        if id(msg) not in sources:
            continue
        item = sources[id(msg)]
        # 只有真实收发记录有平台时间，模型 Item 的投影时刻不是历史时间。
        timestamp = None
        if isinstance(msg, SessionBackedMessage) and message_timestamps:
            if received_at := message_timestamps.get(msg.message_id):
                timestamp = datetime.fromtimestamp(received_at)
        message = build_history_message(item, nickname, records, batch_ids, history_targets, timestamp=timestamp)
        if message is not None:
            if timestamp is not None:
                if previous_context_timestamp is not None and previous_context_timestamp.date() != timestamp.date():
                    MaisakaChatLoopService._append_time_user_message(previous, timestamp)
                previous_context_timestamp = timestamp
            if message["role"] == "user" and not item.get("is_notify") and _anchor_of(item) not in batch_ids:
                chat_indices.append(len(previous))
            previous.append(message)
            selected_ids.add(id(item))
    # 跨日时间提示由本方法生成，不能代替真实 user 消息充当工具调用锚点
    MaisakaChatLoopService._validate_function_call_context_anchors(history_context_items)
    if turn is not None:
        turn.selected_history_indices = {i for i, item in enumerate(turn.history_source) if id(item) in selected_ids}
    if records:
        from ..chat.image_system.image_manager import ImageManager

        previous = await asyncio.to_thread(
            refresh_chat_history_visual_placeholders, previous, records, ImageManager.get_cached_image_description,
        )
    if chat_history is not None:
        chat_history[:] = [previous[i] for i in chat_indices]
    messages.extend(previous)
    marker = render_template(BATCH_MARKER, count=len(entries), nickname=nickname)
    messages.append({"role": "user", "content": [{"type": "text", "text": marker}]})
    for item in entries:
        incoming = item.get("_session_message")
        if incoming and incoming.session_id == session_id and incoming.received_at:
            timestamp = datetime.fromtimestamp(incoming.received_at)
            if previous_context_timestamp is not None and previous_context_timestamp.date() != timestamp.date():
                MaisakaChatLoopService._append_time_user_message(messages, timestamp)
            previous_context_timestamp = timestamp
        messages.append(await build_planner_entry(item, turn, chat_history))
    if turn is not None:
        turn.previous_context_timestamp = previous_context_timestamp
    return messages, trimmed, anchor


class MaisakaChatLoopService:
    """插件实例共享 Provider 和人格设置，聊天场景、历史和等待次数按会话读取。"""

    def __init__(
        self, context: "Context", plugin: Optional["MaiBot"], persona_styles: Optional[PersonaStyles],
        scene: Optional[ChatScene],
    ) -> None:
        self.context = context
        self.plugin = plugin
        self.persona_styles = persona_styles
        self._fixed_scene = scene

    async def _resolve_persona_prompt(self, event=None) -> str:
        """解析人格 prompt，取不到时回退到配置值。"""
        persona_id = global_config.personality.personality.strip()
        try:
            manager = self.context.persona_manager
            if not manager:
                return persona_id
            if persona_id:
                persona = manager.get_persona_v3_by_id(persona_id)
            else:
                persona = await manager.get_default_persona_v3(
                    umo=event.unified_msg_origin if event is not None else None
                )
            if persona and persona.get("prompt"):
                return persona["prompt"]
        except Exception as e:
            logger.warning(f"[MaiBot] 解析人格失败: {e}")
        return persona_id

    @staticmethod
    def _log_prompt_cache_usage(
        *,
        request_kind: str,
        prompt_tokens: int,
        prompt_cache_hit_tokens: int,
        prompt_cache_miss_tokens: int,
    ) -> None:
        """记录模型 KV cache 命中情况。"""

        prompt_cache_total_tokens = prompt_cache_hit_tokens + prompt_cache_miss_tokens
        prompt_cache_hit_rate = (
            prompt_cache_hit_tokens / prompt_cache_total_tokens * 100 if prompt_cache_total_tokens > 0 else 0
        )
        logger.info(
            f"Planner缓存 [{request_kind}] 输入={prompt_tokens} "
            f"命中={prompt_cache_hit_tokens} 未命中={prompt_cache_miss_tokens} "
            f"命中率={prompt_cache_hit_rate:.2f}%"
        )

    def _build_chat_system_prompt(
        self, turn: "PlannerTurn", entries: Sequence[dict], runtime: Optional["ChatRuntime"],
    ) -> str:
        """基于当前配置实时构造主聊天系统提示词。"""

        # 普通聊天模板自己写明了名字：昵称说明跟在名字之后，且只说明与名字不同的昵称
        bot_nickname_notice = self._build_bot_nickname_notice(
            entries, turn.scene_prompts, runtime, turn.session_id, skip_same_as_bot_name=True,
        )
        system_prompt = load_prompt(
            self._get_chat_prompt_name(turn),
            **self.build_prompt_template_context(turn.scene_prompts, turn.persona, bot_nickname_notice),
        )
        if attention_drift := turn.scene_prompts.attention_drift_block():
            system_prompt += f"\n\n{attention_drift}"
        return system_prompt

    def _build_planner_final_user_reminder(self, turn: "PlannerTurn") -> str:
        """构造每轮 Planner 请求末尾的一次性 user 提醒。"""

        prompt_name = self._get_chat_prompt_name(turn)
        if prompt_name == "maisaka_chat_lightweight":
            return ""
        instruction = {
            "maisaka_chat": "planner_turn_action",
            "maisaka_chat_passive": "planner_turn_passive",
            "planner_default_private": "planner_turn_action",
            "planner_passive_private": "planner_turn_passive",
        }[prompt_name]
        return load_prompt(instruction, bot_name=global_config.bot.nickname.strip()).strip()

    def _get_chat_prompt_name(self, turn: "PlannerTurn") -> str:
        """选择当前聊天使用的 Planner 模板。"""

        if turn.lightweight_private:
            return "maisaka_chat_lightweight"
        scene = self._fixed_scene or get_session_scene(turn.session_id)
        if turn.passive_replyer:
            return "maisaka_chat_passive" if scene.is_group else "planner_passive_private"
        return "maisaka_chat" if scene.is_group else "planner_default_private"

    def _build_bot_alias_notice(self) -> str:
        """构造普通聊天模板中紧跟在名字之后的别名说明；没有配置别名时为空。"""

        alias_names = [alias_name.strip() for alias_name in global_config.bot.alias_names if alias_name.strip()]
        if not alias_names:
            return ""
        return localized_text(
            {
                "en-US": f"; some people also call you {', '.join(alias_names)}",
                "ja-JP": f"（{'、'.join(alias_names)}と呼ぶ人もいます）",
                "zh-CN": f"，还有人叫你{'、'.join(alias_names)}",
            }
        )

    @property
    def behavior_style_prompt(self) -> str:
        """获取当前生效的行为风格提示词，对齐上游 `behavior_style_prompt` 属性。"""

        return self.persona_styles.behavior_style() if self.persona_styles is not None else ""

    @staticmethod
    def _coerce_int(value: Any, default: int = 0) -> int:
        """将任意值安全转换为整数。

        Args:
            value: 待转换的输入值。
            default: 转换失败时的默认值。

        Returns:
            int: 转换后的整数结果。
        """

        try:
            return int(value)
        except (TypeError, ValueError):
            return default

    @staticmethod
    def _localized_text(variants: Dict[str, str]) -> str:
        """按当前 locale 选择文案，对齐上游 `_localized_text()`。"""

        return localized_text(variants)

    @staticmethod
    def _build_chat_attention_block(prompts: ChatPromptProfile) -> str:
        """构建当前场景的注意力提示块，对齐上游 `_build_chat_attention_block()`。"""

        return prompts.planner_attention_block()

    @staticmethod
    def _build_query_memory_rule(prompts: ChatPromptProfile) -> str:
        """构建记忆检索工具使用规则，对齐上游 `_build_query_memory_rule()`。"""

        return prompts.query_memory_rule() if global_config.a_memorix.plugin.enabled else ""

    @staticmethod
    def _get_chat_prompt_for_chat(turn: "PlannerTurn") -> str:
        """读取当前会话专属提示词，对齐上游 `_get_chat_prompt_for_chat()`。"""

        if not turn.session_id:
            return ""
        return ChatConfigUtils.get_chat_prompt_for_chat(
            turn.session_id,
            None if turn.event is None else not turn.event.is_private_chat(),
        ).strip()

    @staticmethod
    def _resolve_enable_visual_message(request_kind: str, enable_visual_message: Optional[bool]) -> bool:
        """解析本次上下文装配是否允许视觉消息，对齐上游 `_resolve_enable_visual_message()`。"""

        if enable_visual_message is not None:
            return enable_visual_message
        return request_kind != "expression_selector"

    def build_prompt_template_context(
        self, prompts: ChatPromptProfile, persona: str, bot_nickname_notice: str = "",
    ) -> Dict[str, str]:
        """构造 Maisaka prompt 模板的公共渲染参数。"""

        # 决策上下文用人设 + 行动准则，回复时随机抽取的说话风格不参与判定。
        attention_block = self._build_chat_attention_block(prompts)
        return {
            "bot_name": global_config.bot.nickname,
            "bot_alias_notice": self._build_bot_alias_notice(),
            # 昵称说明另起一行跟在名字、人格特征和行为风格之后；没有需要说明的昵称时不占行
            "bot_nickname_notice": f"\n{bot_nickname_notice}" if bot_nickname_notice else "",
            "personality": persona.strip(),
            "behavior_style": self.behavior_style_prompt,
            "message_format_section": MESSAGE_FORMAT_SECTION,
            "group_chat_attention_block": attention_block,
            "private_chat_attention_block": attention_block,
            "query_memory_rule": self._build_query_memory_rule(prompts),
        }

    @staticmethod
    def _build_time_user_message(timestamp: datetime) -> str:
        """构建统一格式的时间提示消息。"""

        return f"时间：{timestamp.strftime('%Y-%m-%d %H:%M:%S')}"

    @staticmethod
    def _build_current_time_user_message() -> str:
        """构建追加到请求末尾的当前时间消息。"""

        return MaisakaChatLoopService._build_time_user_message(datetime.now())

    @staticmethod
    def _append_time_user_message(items: List[dict], timestamp: datetime) -> None:
        """向请求消息列表追加一条时间提示。"""

        items.append({"role": "user", "content": MaisakaChatLoopService._build_time_user_message(timestamp)})

    def _build_current_chat_attention_tail_message(self, turn: "PlannerTurn") -> str:
        """构建追加到请求末尾的当前聊天专属注意事项。"""

        chat_prompt = self._get_chat_prompt_for_chat(turn)
        if not chat_prompt:
            return ""
        return f"当前聊天额外注意事项：\n{chat_prompt}"

    def _build_bot_nickname_notice(
        self, entries: Sequence[dict], prompts: ChatPromptProfile, runtime: Optional["ChatRuntime"],
        session_id: str, *, skip_same_as_bot_name: bool = False,
    ) -> str:
        """从本会话的真实 @ 信息更新昵称，在上下文前说明 bot 的平台身份。"""

        platform = runtime._bot_platform if runtime else ""
        nickname = runtime._bot_platform_nickname if runtime else ""
        cardname = runtime._bot_group_cardname if runtime else ""
        # 按历史顺序更新，保留最近一次明确提供的昵称；不要把配置昵称当成平台信息。
        for entry in entries:
            message = entry.get("_session_message")
            if not message or not message.bot_user_id or message.session_id != session_id:
                continue
            for component in message.raw_message.components:
                if not isinstance(component, AtComponent) or component.target_user_id != message.bot_user_id:
                    continue
                if component.uses_configured_bot_nickname:
                    continue
                platform = message.platform
                if component.target_user_nickname:
                    nickname = component.target_user_nickname
                cardname = prompts.update_group_cardname(cardname, component.target_user_cardname)
        if runtime is not None:
            runtime._bot_platform = platform
            runtime._bot_platform_nickname = nickname
            runtime._bot_group_cardname = cardname

        bot_name = global_config.bot.nickname.strip()
        lines: List[str] = []
        if nickname and not (skip_same_as_bot_name and nickname == bot_name):
            lines.append(localized_text({
                "zh-CN": f"你在 {platform} 平台的昵称是“{nickname}”。",
                "en-US": f'Your nickname on {platform} is "{nickname}".',
                "ja-JP": f"{platform} でのあなたのニックネームは「{nickname}」です。",
            }))
        if notice := prompts.group_cardname_notice(
            cardname, bot_name, skip_same_as_bot_name,
        ):
            lines.append(notice)
        return "".join(lines)

    async def _build_request_messages(
        self,
        event: Optional["AstrMessageEvent"],
        session_id: str,
        entries: List[dict],
        provider: Provider,
        turn: "PlannerTurn",
    ) -> Tuple[str, List[dict]]:
        """构造发给大模型的消息列表，按宿主接口拆分 system_prompt 与 contexts。"""

        turn.persona = await self._resolve_persona_prompt(event)
        scene = self._fixed_scene or get_session_scene(session_id)
        turn.scene_prompts = scene.prompts if event is not None or self._fixed_scene is not None else get_prompt_profile(None)
        max_context_size = scene.max_context_size if event is not None else global_config.chat.max_context_size
        runtime = None if self.plugin is None else self.plugin.runtime_of(session_id)
        async with runtime.history_lock if runtime else nullcontext():
            system_prompt = self._build_chat_system_prompt(turn, entries, runtime)
            messages, trimmed, anchor = await build_decision_context(
                self.context.conversation_manager,
                session_id,
                system_prompt,
                global_config.bot.nickname,
                max_context_size,
                entries,
                trimmed_count=runtime._trimmed_count if runtime else None,
                tool_history=runtime.tool_history if runtime else None,
                trimmed_anchor=runtime._trimmed_anchor if runtime else "",
                message_timestamps=runtime.message_timestamps if runtime else None,
                history_targets=turn.history_targets,
                chat_history=turn.chat_history,
                provider=provider if runtime else None, runtime=runtime, turn=turn,
            )
            if runtime is not None:
                runtime.set_trimmed_count(trimmed, anchor)
        # 连续定时等待的提醒与每轮行动提醒不在这里拼：它们是「当轮即时提示」，
        # 由调用方在每次请求前追加，工具往返之后也不该残留上一轮的提醒。
        return messages[0]["content"], messages[1:]

    def _tail_user_messages(self, turn: "PlannerTurn") -> List[dict]:
        """历史和注入消息之后追加当轮即时提示；工具往返时不重放上一轮的提醒。"""

        tail_user_messages = []
        if not turn.lightweight_private and self.plugin is not None:
            wait_count = self.plugin.runtime_of(turn.session_id)._consecutive_wait_count
            tail_user_messages = build_consecutive_wait_reminders(wait_count)
        normalized_injected_items: List[dict] = []
        current_chat_attention = self._build_current_chat_attention_tail_message(turn)
        final_user_messages = [
            self._build_current_time_user_message(),
            *tail_user_messages,
            current_chat_attention,
        ]
        for injected_message in final_user_messages:
            normalized_message = injected_message.strip()
            if not normalized_message:
                continue
            normalized_injected_items.append({"role": "user", "content": normalized_message})

        normalized_final_user_message = self._build_planner_final_user_reminder(turn)
        if normalized_final_user_message:
            normalized_injected_items.append({"role": "user", "content": normalized_final_user_message})
        return normalized_injected_items

    @staticmethod
    def _validate_function_call_context_anchors(items: Sequence[ContextItem]) -> None:
        """禁止请求历史从缺少 user/function output 锚点的工具调用开始。"""

        has_function_call_anchor = False
        for item in items:
            if isinstance(item, (UserMessageItem, FunctionCallOutputItem)):
                has_function_call_anchor = True
                continue
            if isinstance(item, FunctionCallItem) and not has_function_call_anchor:
                raise ValueError(
                    f"请求上下文中的 function call 缺少前置 user/function output 锚点: call_id={item.tool_call.call_id}"
                )

    async def chat_loop_step(
        self, provider: Provider, system_prompt: str, prompt: str, contexts: List[dict],
        tool_set: ToolSet, tool_choice: str, *, turn: "PlannerTurn", collected: Optional[List[str]] = None,
    ) -> Tuple[ChatResponse, Optional[PlannerActionJudgment]]:
        """执行一轮 Maisaka 规划器请求。流式片段用于中断展示，完整响应供行动和回放。"""
        session_id = turn.session_id
        logical_turn_id = turn.logical_turn_id
        all_tools = [item["function"] for item in tool_set.openai_schema()]
        llm_started_at = time.perf_counter()
        if collected is None:
            last = await provider.text_chat(
                prompt=prompt or None, system_prompt=system_prompt, contexts=contexts,
                func_tool=tool_set, tool_choice=tool_choice,
            )
        else:
            last = None
            async for response in provider.text_chat_stream(
                prompt=prompt or None,
                system_prompt=system_prompt,
                contexts=contexts,
                func_tool=tool_set,
                tool_choice=tool_choice,
            ):
                if response.is_chunk and response.role != "err":
                    if chunk := response.completion_text:
                        collected.append(chunk)
                    continue
                last = response
                if last.role == "err":
                    break
                collected[:] = [response.completion_text] if response.completion_text else []
            if last is None:
                raise EmptyModelOutputError(f"planner 流式请求未收到完整响应。session={session_id}")
        if last.role == "err":
            raise RuntimeError(f"Planner 模型请求失败：{last.completion_text}")
        # 正文、思考和工具调用皆无才算空回复。只返回加密思考签名也算有效响应。
        if (
            not (last.completion_text or "").strip()
            and not (last.reasoning_content or "").strip()
            and not last.reasoning_signature
            and not last.tools_call_name
        ):
            raise EmptyModelOutputError(f"planner 响应无正文、无思考、无工具调用。session={session_id}")

        built_messages = [{"role": "system", "content": system_prompt}, *contexts]
        if prompt:
            built_messages.append({"role": "user", "content": prompt})
        if self.plugin is not None:
            prefix = text_history(built_messages[1:])
            request = ResponseRequest(
                provider=provider, system_prompt=system_prompt, contexts=prefix,
                tool_options=all_tools,
                cid=turn.conversation_id, source=turn.history_source, selected_indices=turn.selected_history_indices,
                message_ids=turn.batch_message_ids.copy(),
                tool_call_ids={item["tool_call_id"] for item in prefix if item["role"] == "tool"},
            )
            self.plugin.runtime_of(session_id).planner_request_snapshot = await asyncio.to_thread(request.detached_snapshot)
        # Provider 原生推理与 Planner 显式正文语义不同，必须分别保留。
        final_output_items = bind_output_items_to_turn(planner_output_items(last), logical_turn_id)
        llm_duration_ms = round((time.perf_counter() - llm_started_at) * 1000, 2)
        usage = last.usage
        prompt_tokens = usage.input if usage else 0
        completion_tokens = usage.output if usage else 0
        total_tokens = usage.total if usage else 0
        prompt_cache_hit_tokens = usage.input_cached if usage else 0
        prompt_cache_miss_tokens = usage.input_other if usage else 0
        if usage is not None:
            self._log_prompt_cache_usage(
                request_kind="planner",
                prompt_tokens=prompt_tokens,
                prompt_cache_hit_tokens=prompt_cache_hit_tokens,
                prompt_cache_miss_tokens=prompt_cache_miss_tokens,
            )
        action_judgment = None
        if not turn.passive_replyer and not last.tools_call_name and last.completion_text:
            action_judgment = await complete_missing_planner_action(
                final_output_items, all_tools, session_id=session_id,
                logical_turn_id=logical_turn_id, provider=provider,
                chat_history=await asyncio.to_thread(project_chat_messages, turn.chat_history, session_id),
            )
            if action_judgment is not None:
                final_output_items = (*final_output_items, action_judgment.tool_call)
                llm_duration_ms = round((time.perf_counter() - llm_started_at) * 1000, 2)
        tool_schemas = {tool["name"]: tool["parameters"] for tool in all_tools}
        missing_tool_names = {
            call.func_name for call in get_response_tool_calls(final_output_items)
            if call.func_name not in tool_schemas
        }
        for name in missing_tool_names:
            if spec := turn.runtime.spec_of(name):
                tool_schemas[name] = spec["parameters"]
        final_output_items = filter_tool_call_items(final_output_items, tool_schemas)
        display_model_name = provider.get_model() if isinstance(provider, Provider) else ""

        return ChatResponse(
            output_items=tuple(final_output_items),
            host_response=last,
            request_messages=list(built_messages),
            selected_history_count=len(turn.selected_history_indices),
            tool_count=len(all_tools),
            prompt_tokens=prompt_tokens,
            built_message_count=len(built_messages),
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            model_name=display_model_name,
            duration_ms=llm_duration_ms,
            prompt_cache_hit_tokens=prompt_cache_hit_tokens,
            prompt_cache_miss_tokens=prompt_cache_miss_tokens,
        ), action_judgment

    @staticmethod
    def select_llm_context_messages(
        chat_history: List[LLMContextMessage],
        *,
        enable_visual_message: Optional[bool] = None,
        request_kind: str = "planner",
        max_context_size: Optional[int] = None,
        is_group_chat: Optional[bool] = None,
    ) -> Tuple[List[LLMContextMessage], str]:
        """选择LLM上下文消息"""

        filtered_history = MaisakaChatLoopService._filter_history_for_request_kind(
            chat_history,
            request_kind=request_kind,
        )
        base_context_size = max(1, int(max_context_size or global_config.chat.max_context_size))
        effective_context_size = max(
            MIN_RETAINED_CHAT_MESSAGES,
            int(base_context_size * CONTEXT_SELECTION_CACHE_STABILITY_RATIO),
        )
        selected_indices: List[int] = []
        counted_message_count = 0

        active_enable_visual_message = MaisakaChatLoopService._resolve_enable_visual_message(
            request_kind, enable_visual_message
        )
        always_selected_indices = MaisakaChatLoopService._collect_always_selected_reference_indices(
            filtered_history,
            enable_visual_message=active_enable_visual_message,
        )

        for index in range(len(filtered_history) - 1, -1, -1):
            message = filtered_history[index]
            if (
                build_context_items_from_history_entry(
                    message,
                    enable_visual_message=active_enable_visual_message,
                )
                == ()
            ):
                continue

            selected_indices.append(index)
            if message.count_in_context:
                counted_message_count += 1
                if max_context_size != 0 and counted_message_count >= effective_context_size:
                    break

        selected_indices = sorted({*always_selected_indices, *selected_indices})

        if not selected_indices:
            return [], "实际发送 0 条上下文（tool 0 条，聊天消息 0 条）"

        selected_history = [filtered_history[index] for index in selected_indices]
        selected_context_count_before_tool_expansion = sum(
            1 for message in selected_history if message.count_in_context
        )
        selected_history = MaisakaChatLoopService._expand_selected_tool_turns(
            filtered_history,
            selected_history,
        )
        selected_history, _ = normalize_tool_call_result_pairs(selected_history)
        selected_context_count = sum(1 for message in selected_history if message.count_in_context)
        tool_turn_overflow = max(0, selected_context_count - effective_context_size) if max_context_size != 0 else 0
        if tool_turn_overflow > 0:
            logger.info(
                "上下文选择为保持完整工具轮次允许超出窗口: "
                f"request_kind={request_kind} window={effective_context_size} "
                f"before_expansion={selected_context_count_before_tool_expansion} "
                f"after_expansion={selected_context_count} overflow={tool_turn_overflow}"
            )
        tool_message_count = sum(1 for message in selected_history if isinstance(message, ToolResultMessage))
        normal_message_count = selected_context_count
        stability_text = f"|cache_window {base_context_size}->{effective_context_size}" if max_context_size != 0 else ""
        overflow_text = f"|tool_turn_overflow +{tool_turn_overflow}" if tool_turn_overflow else ""
        selection_reason = (
            f"实际发送 {len(selected_history)} 条上下文"
            f"|聊天消息 {normal_message_count} 条|tool {tool_message_count} 条"
            f"{stability_text}{overflow_text}"
        )
        return (
            selected_history,
            selection_reason,
        )

    @staticmethod
    def _expand_selected_tool_turns(
        full_history: Sequence[LLMContextMessage],
        selected_history: Sequence[LLMContextMessage],
    ) -> List[LLMContextMessage]:
        """预算命中工具循环任意条目时，按 logical_turn_id 补齐整个循环。"""

        tool_turn_ids = {
            logical_turn_id
            for message in full_history
            if isinstance(message, (ModelOutputContextMessage, ToolResultMessage))
            if (logical_turn_id := MaisakaChatLoopService._get_history_logical_turn_id(message))
            if isinstance(message, ToolResultMessage) or bool(message.tool_calls)
        }
        selected_turn_ids = {
            logical_turn_id
            for message in selected_history
            if (logical_turn_id := MaisakaChatLoopService._get_history_logical_turn_id(message)) in tool_turn_ids
        }
        selected_ids = {id(message) for message in selected_history}
        anchor_index_by_turn_id = collect_tool_turn_anchor_indices(list(full_history), selected_turn_ids)

        # logical_turn_id 只绑定模型输出和工具结果；窗口命中工具轮次时，还必须补回
        # 该轮次之前最近的真实 user 上下文，避免请求从 function call 开始。
        for anchor_index in anchor_index_by_turn_id.values():
            selected_ids.add(id(full_history[anchor_index]))

        return [
            message
            for message in full_history
            if id(message) in selected_ids
            or MaisakaChatLoopService._get_history_logical_turn_id(message) in selected_turn_ids
        ]

    @staticmethod
    def _get_history_logical_turn_id(message: LLMContextMessage) -> str | None:
        """读取模型输出或工具结果所属 logical turn。"""

        if isinstance(message, ModelOutputContextMessage):
            return message.output_item.meta.logical_turn_id
        if isinstance(message, ToolResultMessage):
            return message.logical_turn_id
        return None

    @staticmethod
    def _collect_always_selected_reference_indices(
        chat_history: List[LLMContextMessage],
        *,
        enable_visual_message: bool,
    ) -> List[int]:
        """收集需要长期随请求发送的参考消息索引。"""

        selected_indices: List[int] = []
        for index, message in enumerate(chat_history):
            if not (
                isinstance(message, ContextSummaryMessage)
                or isinstance(message, ReferenceMessage) and message.reference_type == ReferenceMessageType.CONTEXT_RESTORE
            ):
                continue
            if not build_context_items_from_history_entry(message, enable_visual_message=enable_visual_message):
                continue
            selected_indices.append(index)
        return selected_indices

    @staticmethod
    def _filter_history_for_request_kind(
        selected_history: List[LLMContextMessage],
        *,
        request_kind: str,
    ) -> List[LLMContextMessage]:
        """按请求类型过滤不应暴露的历史工具链。"""

        if request_kind == "expression_selector":
            return [message for message in selected_history if isinstance(message, SessionBackedMessage)]

        if request_kind != "planner":
            return [message for message in selected_history if not isinstance(message, ContextSummaryMessage)]

        return selected_history
