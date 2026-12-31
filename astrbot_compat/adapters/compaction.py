"""AstrBot 的 Planner 请求前缀和 conversation 到 MaiSaka 消息的投影。"""

from copy import deepcopy
from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional, Sequence, Set, Tuple
import json
import re

from ..core.entries import _normalise_content, history_sender
from ..core.tooling import LLMResponse, Provider, ToolSet, build_tool_set
from ..utils.persist import QUOTED_MESSAGE_HEAD, _anchor_of, _item_text, context_summary_text, quoted_target_of
from ...src.chat.message_receive.message import MessageInfo, SessionMessage, UserInfo
from ...src.common.data_models.message_component_data_model import MessageSequence, ReplyComponent
from ...src.llm_models.payload_content.context_item import (
    ContextItem, ContextItemMeta, ContextToolCall, FunctionCallItem, get_item_text,
)
from ...src.maisaka.context.message_id_alias import to_display_message_id
from ...src.maisaka.context.messages import (
    ContentContextMessage, LLMContextMessage, ModelOutputContextMessage, SessionBackedMessage, ToolResultMessage,
)
from ...src.maisaka.utils.tool_record_payload import omit_large_media


@dataclass(slots=True)
class ResponseRequest:
    """一次成功请求的可重用前缀。只保留声明，不保存工具执行器、事件或中断回调。"""

    provider: Provider
    system_prompt: str
    contexts: List[dict]
    tool_options: List[dict] = field(default_factory=list)
    context_items: List[ContextItem] = field(default_factory=list)
    cid: str = ""
    source: List[dict] = field(default_factory=list)
    selected_indices: Set[int] = field(default_factory=set)
    message_ids: Set[str] = field(default_factory=set)
    tool_call_ids: Set[str] = field(default_factory=set)

    def detached_snapshot(self) -> "ResponseRequest":
        """Provider 归宿主管理，模型输入与下一次请求分离。"""
        return replace(
            self, contexts=deepcopy(self.contexts), tool_options=deepcopy(self.tool_options),
            context_items=list(self.context_items), source=deepcopy(self.source),
            selected_indices=self.selected_indices.copy(), message_ids=self.message_ids.copy(),
            tool_call_ids=self.tool_call_ids.copy(),
        )

    async def generate_response_from_snapshot(
        self, session_id: str, *, tool_set: Optional[ToolSet] = None,
    ) -> LLMResponse:
        """最后一条 user 走 prompt；追加任务不能沿用强制工具调用模式。"""
        contexts = deepcopy(self.contexts)
        contexts.extend({"role": "user", "content": get_item_text(item)} for item in self.context_items[:-1])
        return await self.provider.text_chat(
            session_id=session_id, system_prompt=self.system_prompt, contexts=contexts,
            prompt=get_item_text(self.context_items[-1]), tool_choice="auto",
            func_tool=tool_set if tool_set is not None else build_tool_set(self.tool_options),
        )


class HostChatMessage(ContentContextMessage):
    """没有独立消息编号的宿主收发记录占用聊天窗口，但不能成为引用目标。"""

    count_in_context = True


def project_messages(
    items: Sequence[dict], session_id: str, *, for_selection: bool = False,
) -> Dict[int, List[LLMContextMessage]]:
    """拆分宿主并行调用，保留引用和回执成败。未记录的时间与执行状态不补造。"""
    projected: Dict[int, List[LLMContextMessage]] = {}
    call_turns: Dict[str, Tuple[str, str]] = {}
    anchor_index = -1
    for index, item in enumerate(items):
        messages: List[LLMContextMessage] = []
        projected[id(item)] = messages
        role = item["role"]
        if role not in {"user", "assistant", "tool"}:
            continue
        if calls := item.get("tool_calls"):
            # Provider 的调用编号只在一次响应内唯一。选窗时按响应位置区分同名调用，
            # 选窗只分析调用关系，不解析参数；摘要及实际发送仍使用原始编号和参数。
            if for_selection:
                call_turns.clear()
            turn_id = item.get("logical_turn_id") or (f"anchor:{anchor_index}" if for_selection else calls[0]["id"])
            for call in calls:
                function = call["function"]
                call_id = f"{index}:{call['id']}" if for_selection else call["id"]
                tool_call = ContextToolCall.create(
                    call_id=call_id, func_name=function["name"],
                    args=None if for_selection else json.loads(omit_large_media(function["arguments"] or "{}")),
                )
                call_turns[call["id"]] = (call_id, turn_id)
                meta = ContextItemMeta.create(logical_turn_id=turn_id)
                messages.append(ModelOutputContextMessage(FunctionCallItem(meta=meta, tool_call=tool_call)))
            continue
        if role == "user" and not item.get("is_notify"):
            anchor_index = index
        content = _normalise_content(item.get("content"))
        message_id = _anchor_of(item)
        user_id, nickname = "", ""
        if message_id and isinstance(content, list):
            user_id, nickname = history_sender(content)
            content = [part for index, part in enumerate(content[:-1])
                       if not index or not part["text"].startswith("<system_reminder>")]
        text = omit_large_media(_item_text({"content": content}).strip())
        if role == "tool":
            raw_id = item["tool_call_id"]
            call_id, turn_id = call_turns.get(raw_id, (raw_id, raw_id))
            messages.append(ToolResultMessage(
                content=text, timestamp=None, tool_call_id=call_id, logical_turn_id=turn_id,
                tool_name=item.get("tool_name", ""), success=item.get("success"),
            ))
        elif item.get("is_notify"):
            messages.append(ContentContextMessage(
                raw_message=MessageSequence([]).text(text), visible_text=text, timestamp=None, source_kind="notify",
            ))
        elif message_id:
            sequence = MessageSequence([]).text(text)
            if quote_id := quoted_target_of(item):
                sequence.components.append(ReplyComponent(target_message_id=quote_id))
            original = SessionMessage(
                session_id=session_id, message_id=message_id, raw_message=sequence, processed_plain_text=text,
                message_info=MessageInfo(user_info=UserInfo(user_id=user_id, user_nickname=nickname)),
            )
            messages.append(SessionBackedMessage.from_session_message(original, raw_message=sequence, visible_text=text))
        elif text:
            messages.append(HostChatMessage(
                raw_message=MessageSequence([]).text(text), visible_text=text, timestamp=None,
                source_kind="user" if for_selection else role,
            ))
    return projected


def project_chat_messages(items: Sequence[dict], session_id: str) -> List[ContentContextMessage]:
    """投影选中的聊天窗口。判断器可见引用，词频只统计正文；宿主未保存的消息编号不补造。"""
    messages: List[ContentContextMessage] = []
    for item in items:
        if (
            item["role"] not in {"user", "assistant"} or item.get("tool_calls") or item.get("is_notify")
            or context_summary_text(item) is not None
        ):
            continue
        content = _normalise_content(item.get("content"))
        if not content:
            continue
        message_id = ""
        if isinstance(content, list):
            message_id = to_display_message_id(_anchor_of(item))
            if message_id:
                content = content[:-1]
            blocks = [part["text"] for index, part in enumerate(content)
                      if not index or not part["text"].startswith("<system_reminder>")]
        else:
            blocks = [content]
        if not blocks or blocks[0].startswith(("[本批新消息]", QUOTED_MESSAGE_HEAD)):
            continue
        is_self = item["role"] == "assistant"
        if not message_id and (prefix := re.match(r"^<message\b[^>]*>", blocks[0], re.IGNORECASE)):
            is_self = is_self or 'is_self_message="true"' in prefix[0]
            if match := re.search(r'\bmsg_id="([^"]+)"', prefix[0]):
                message_id = match[1]
        sequence = MessageSequence([]).text(blocks[0])
        visible_text = "\n".join(blocks)
        if message_id:
            original = SessionMessage(
                session_id=session_id, message_id=message_id, raw_message=sequence,
                processed_plain_text=blocks[0], is_bot=is_self,
            )
            messages.append(SessionBackedMessage.from_session_message(
                original, raw_message=sequence, visible_text=visible_text, source_kind="assistant" if is_self else "user",
            ))
        else:
            messages.append(ContentContextMessage(
                raw_message=sequence, visible_text=visible_text, timestamp=None,
                source_kind="host_assistant" if is_self else "host_user",
            ))
    return messages
