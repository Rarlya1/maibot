"""将较早的对话压缩为常驻的滚动状态，近期原文继续保留。"""

from dataclasses import dataclass
from pydantic import BaseModel, ConfigDict, Field, field_validator
from typing import Dict, List, Sequence, Tuple
import asyncio
import json

from ....astrbot_compat.adapters.compaction import ResponseRequest
from ...common.data_models.message_component_data_model import ReplyComponent
from ...common.llm_json import validate_llm_json
from ...common.logger import get_logger
from ...common.prompt_i18n import load_prompt
from ...llm_models.payload_content.context_item import ContextItemBuilder, RoleType

from .messages import (
    LLMContextMessage,
    ModelOutputContextMessage,
    ReferenceMessage,
    SessionBackedMessage,
    ToolResultMessage,
)

logger = get_logger("maisaka_context_compaction")
COMPACTION_RETRY_INSTRUCTION = (
    "上一次未能生成可用的对话摘要。请重新根据前面的对话资料和摘要要求生成摘要。\n"
    "这是摘要任务，禁止调用任何工具，包括 reply、wait 或其他工具；"
    "不要执行或继续此前 Planner 的动作流程。\n"
    "直接输出合法的摘要 JSON 对象，不加代码块、分析或解释。"
    "使用 topics、background、progress、pending、agreements 五个分类，值均为字符串数组；"
    "没有内容的分类使用空数组。保留仍有用的实际对话信息，不要返回空摘要。"
)
STATE_LABELS: Dict[str, str] = {
    "topics": "当前话题",
    "background": "关键背景",
    "progress": "进展与结论",
    "pending": "未完事项",
    "agreements": "对话约定",
}


class ConversationState(BaseModel):
    """可接续对话的状态；缺失分类补为空数组，额外字段不参与摘要。"""

    model_config = ConfigDict(extra="ignore")

    topics: List[str] = Field(default_factory=list)
    background: List[str] = Field(default_factory=list)
    progress: List[str] = Field(default_factory=list)
    pending: List[str] = Field(default_factory=list)
    agreements: List[str] = Field(default_factory=list)

    @field_validator("*")
    @classmethod
    def clean_entries(cls, entries: List[str]) -> List[str]:
        return list(dict.fromkeys(entry.strip() for entry in entries if entry.strip()))

    def render(self) -> str:
        data = self.model_dump()
        return "\n\n".join(
            f"{label}:\n" + "\n".join(f"- {entry}" for entry in data[key])
            for key, label in STATE_LABELS.items()
            if data[key]
        )


@dataclass(slots=True)
class ContextSummaryMessage(ReferenceMessage):
    """常驻 Planner 的内部状态，不伪装成用户消息，也不占近期消息条数。"""

    remaining_uses_value: int | None = None
    display_prefix: str = "【上下文状态摘要-内部参考】"

    @property
    def source(self) -> str:
        return "context_compaction"


def message_text_for_compaction(message: LLMContextMessage) -> str:
    """将消息、工具参数和执行结果编码为资料，不重放工具调用或模型内部推理。"""

    if isinstance(message, ModelOutputContextMessage):
        if message.role in {"reasoning", "provider_activity", "provider_opaque"}:
            return ""
        calls = message.tool_calls
        if calls:
            return "\n".join(
                json.dumps(
                    {"kind": "tool_call", "call_id": call.call_id, "tool": call.func_name, "args": call.args},
                    ensure_ascii=False,
                )
                for call in calls
            )
    if isinstance(message, ToolResultMessage):
        return json.dumps(
            {
                "kind": "tool_result",
                "call_id": message.tool_call_id,
                "tool": message.tool_name,
                "success": message.success,
                "content": message.content,
            },
            ensure_ascii=False,
        )
    if isinstance(message, SessionBackedMessage):
        user_info = message.original_message.message_info.user_info
        return json.dumps(
            {
                "kind": message.source,
                "message_id": message.message_id,
                "session_id": message.original_message.session_id,
                "speaker": user_info.user_cardname or user_info.user_nickname or user_info.user_id,
                "quotes": [
                    component.target_message_id
                    for component in message.media_sequence.components
                    if isinstance(component, ReplyComponent)
                ],
                "time": message.timestamp.isoformat() if message.timestamp is not None else None,
                "content": message.processed_plain_text,
            },
            ensure_ascii=False,
        )
    return json.dumps(
        {
            "kind": message.source,
            "role": message.role,
            "time": message.timestamp.isoformat() if message.timestamp is not None else None,
            "content": message.processed_plain_text,
        },
        ensure_ascii=False,
    )


@dataclass(frozen=True, slots=True)
class PlannerRequestSnapshot:
    """实际成功的 Planner 请求及其已覆盖的历史对象，仅驻留内存。"""

    request: ResponseRequest
    history: Tuple[LLMContextMessage, ...]


def _build_compaction_request(
    removed_messages: Sequence[LLMContextMessage],
    *,
    planner_snapshot: PlannerRequestSnapshot,
    previous_summary: ContextSummaryMessage | None,
    recent_messages: Sequence[LLMContextMessage],
    source_context: str = "",
) -> ResponseRequest:
    """在线程池构造完整请求，序列化大工具结果和复制图片不占事件循环。"""
    if not removed_messages:
        raise ValueError("没有可压缩的历史内容")
    covered = {id(message) for message in planner_snapshot.history}
    messages = [*removed_messages, *recent_messages]
    if previous_summary is not None:
        messages.insert(0, previous_summary)
    # 未覆盖资料也可能是首次请求未选中的更早消息；保留时间和角色，避免重放未闭合的工具调用。
    seen = set(covered)
    delta = []
    for message in messages:
        if id(message) not in seen:
            seen.add(id(message))
            text = message_text_for_compaction(message)
            if text:
                delta.append(text)
    # 共享聊天携带来源资料并使用独立提示词，普通聊天不注入多会话规则。
    prompt_name = "context_compaction_focus" if source_context else "context_compaction"
    # 无参数的 load_prompt 保留模板原文，需展开转义花括号，避免 JSON 示例以 {{...}} 发给模型。
    instruction = load_prompt(prompt_name).format()
    tail_parts = [
        "<additional_conversation_data>", *delta, "</additional_conversation_data>",
    ]
    if source_context:
        tail_parts.extend(["<conversation_sources>", source_context, "</conversation_sources>"])
    tail = "\n".join([*tail_parts, instruction])
    request = planner_snapshot.request.detached_snapshot()
    request.context_items.append(ContextItemBuilder().set_role(RoleType.User).add_text_content(tail).build())
    # 工具定义、顺序和系统提示沿用 Planner 请求前缀。
    # 压缩仅消费摘要文本，不进入宿主工具执行流程；含工具调用的响应会被拒收。
    return request


async def _generate_compaction_summary(request: ResponseRequest, session_id: str) -> str:
    """请求并校验一份摘要，不执行模型返回的工具调用。"""
    result = await request.generate_response_from_snapshot(session_id)
    if result.tools_call_name:
        raise ValueError("压缩响应包含被禁止的工具调用，拒绝提交摘要")
    rendered = validate_llm_json(result.completion_text, ConversationState).render()
    if not rendered:
        raise ValueError("状态摘要为空")
    return rendered


async def build_context_summary(
    removed_messages: Sequence[LLMContextMessage],
    *,
    planner_snapshot: PlannerRequestSnapshot,
    previous_summary: ContextSummaryMessage | None,
    recent_messages: Sequence[LLMContextMessage],
    session_id: str,
    source_context: str = "",
) -> ContextSummaryMessage:
    """保留 Planner 请求前缀，首次摘要失败后追加纠正指令再尝试一次。"""
    request = await asyncio.to_thread(
        _build_compaction_request, removed_messages, planner_snapshot=planner_snapshot,
        previous_summary=previous_summary, recent_messages=recent_messages,
        source_context=source_context,
    )
    try:
        rendered = await _generate_compaction_summary(request, session_id)
    except Exception:
        logger.warning("上下文压缩首次失败，追加禁止工具调用的摘要指令后重试一次", exc_info=True)
        # 不回放失败响应中的工具调用，避免产生没有执行结果的上下文。
        request.context_items.append(
            ContextItemBuilder().set_role(RoleType.User).add_text_content(COMPACTION_RETRY_INSTRUCTION).build()
        )
        rendered = await _generate_compaction_summary(request, session_id)
    return ContextSummaryMessage(content=rendered, timestamp=removed_messages[-1].timestamp)
