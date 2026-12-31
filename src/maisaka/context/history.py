"""Maisaka 历史消息处理辅助工具。"""

from typing import Dict, List, Set, Tuple, cast

from ....astrbot_compat.utils.persist import MESSAGE_ID_PREFIX, QUOTED_MESSAGE_HEAD, QUOTED_MESSAGE_TAIL
from ...llm_models.payload_content.context_item import ContextItem, FunctionCallItem, RoleType
from ...llm_models.payload_content.context_protocol import (
    analyze_context_item_relations,
    prune_context_items_for_history,
)
from .message_id_alias import to_display_message_id
from .messages import LLMContextMessage, ModelOutputContextMessage, ToolResultMediaMessage, ToolResultMessage


def build_prefixed_message_sequence(
    source_sequence: List[dict],
    planner_prefix: str,
    message_id: str,
) -> List[dict]:
    """基于原始消息序列构造带规划器前缀的新序列。"""

    planner_components = [
        {"type": "text", "text": component["text"]}
        for component in source_sequence
        if component.get("type") == "text" and component.get("text")
    ]
    # 真实编号只在宿主历史中保留。引用块也只转换宿主追加的最后一行，不改正文。
    if message_id and len(planner_components) > 1 and planner_components[-1]["text"] == MESSAGE_ID_PREFIX + message_id:
        planner_components.pop()
    for component in planner_components[1:]:
        text = component["text"]
        if text.startswith(QUOTED_MESSAGE_HEAD) and text.endswith(QUOTED_MESSAGE_TAIL):
            body, marker, quote_id = text[:-len(QUOTED_MESSAGE_TAIL)].rpartition("\n" + MESSAGE_ID_PREFIX)
            if marker:
                component["text"] = f"{body}{marker}{to_display_message_id(quote_id)}{QUOTED_MESSAGE_TAIL}"
    if planner_components:
        planner_components[0]["text"] = f"{planner_prefix}{planner_components[0]['text']}"
    else:
        planner_components.insert(0, {"type": "text", "text": planner_prefix})
    return planner_components


def drop_leading_orphan_tool_results(
    chat_history: List[LLMContextMessage],
) -> Tuple[List[LLMContextMessage], int]:
    """移除历史前缀中缺少对应 tool_call 的工具结果消息。"""

    if not chat_history:
        return chat_history, 0

    available_tool_call_ids = {
        tool_call.call_id
        for message in chat_history
        if isinstance(message, ModelOutputContextMessage)
        for tool_call in message.tool_calls
        if tool_call.call_id
    }

    first_valid_index = 0
    while first_valid_index < len(chat_history):
        message = chat_history[first_valid_index]
        if not isinstance(message, ToolResultMessage):
            break
        if message.tool_call_id in available_tool_call_ids:
            break
        first_valid_index += 1

    if first_valid_index == 0:
        return chat_history, 0
    return chat_history[first_valid_index:], first_valid_index


def drop_orphan_tool_results(
    chat_history: List[LLMContextMessage],
) -> Tuple[List[LLMContextMessage], int]:
    """移除窗口任意位置中缺少对应 tool_call 的工具结果消息。"""

    if not chat_history:
        return chat_history, 0

    available_tool_call_ids = _collect_available_tool_call_ids(chat_history)

    orphan_results = [
        message
        for message in chat_history
        if isinstance(message, ToolResultMessage) and message.tool_call_id not in available_tool_call_ids
    ]
    invalid_turn_ids = {message.logical_turn_id for message in orphan_results if message.logical_turn_id}
    filtered_history: List[LLMContextMessage] = []
    removed_count = 0
    for message in chat_history:
        if _get_logical_turn_id(message) in invalid_turn_ids:
            removed_count += 1
            continue
        if isinstance(message, ToolResultMessage) and message.tool_call_id not in available_tool_call_ids:
            removed_count += 1
            continue
        if _is_orphan_tool_result_media_message(message, available_tool_call_ids):
            removed_count += 1
            continue
        filtered_history.append(message)

    return filtered_history, removed_count


def normalize_tool_call_result_pairs(
    chat_history: List[LLMContextMessage],
    *,
    pending_call_ids: Set[str] | None = None,
) -> Tuple[List[LLMContextMessage], Dict[str, int]]:
    """统一清理并排序工具调用与工具结果，保证发送给模型的工具协议配对完整。"""

    processed_history, orphan_tool_result_count = drop_orphan_tool_results(chat_history)
    processed_history, unanswered_tool_call_count = drop_unanswered_tool_calls(
        processed_history,
        pending_call_ids=pending_call_ids,
    )
    processed_history, moved_tool_result_count = normalize_tool_result_order(processed_history)
    processed_history, invalid_tool_turn_count = drop_invalid_tool_turns(
        processed_history,
        pending_call_ids=pending_call_ids,
    )
    return processed_history, {
        "orphan_tool_results": orphan_tool_result_count,
        "unanswered_tool_calls": unanswered_tool_call_count,
        "moved_tool_results": moved_tool_result_count,
        "invalid_tool_turns": invalid_tool_turn_count,
    }


def collect_tool_turn_anchor_indices(
    chat_history: List[LLMContextMessage],
    logical_turn_ids: Set[str],
) -> Dict[str, int]:
    """定位每个工具轮次之前最近的 user 上下文索引。"""

    first_turn_index_by_id: Dict[str, int] = {}
    for index, message in enumerate(chat_history):
        logical_turn_id = _get_logical_turn_id(message)
        if logical_turn_id in logical_turn_ids and logical_turn_id not in first_turn_index_by_id:
            first_turn_index_by_id[logical_turn_id] = index

    anchor_index_by_turn_id: Dict[str, int] = {}
    for logical_turn_id, first_turn_index in first_turn_index_by_id.items():
        anchor_index = next(
            (index for index in range(first_turn_index - 1, -1, -1) if chat_history[index].role == RoleType.User.value),
            None,
        )
        if anchor_index is not None:
            anchor_index_by_turn_id[logical_turn_id] = anchor_index
    return anchor_index_by_turn_id


def drop_unanswered_tool_calls(
    chat_history: List[LLMContextMessage],
    *,
    pending_call_ids: Set[str] | None = None,
) -> Tuple[List[LLMContextMessage], int]:
    """移除缺少对应工具结果的 assistant tool_call，避免破坏模型请求协议。"""

    if not chat_history:
        return chat_history, 0

    relation_items = _build_tool_relation_items(chat_history)
    relation_report = analyze_context_item_relations(
        relation_items,
        pending_call_ids=pending_call_ids or set(),
    )
    unanswered_call_ids = set(relation_report.unanswered_call_ids)
    if not unanswered_call_ids:
        return chat_history, 0

    unanswered_messages = [
        message
        for message in chat_history
        if isinstance(message, ModelOutputContextMessage)
        and isinstance(message.output_item, FunctionCallItem)
        and message.output_item.tool_call.call_id in unanswered_call_ids
    ]
    invalid_turn_ids = {
        message.output_item.meta.logical_turn_id
        for message in unanswered_messages
        if message.output_item.meta.logical_turn_id
    }
    unanswered_item_ids = {message.output_item.meta.item_id for message in unanswered_messages}
    filtered_history = [
        message
        for message in chat_history
        if _get_logical_turn_id(message) not in invalid_turn_ids
        and not (
            isinstance(message, ModelOutputContextMessage)
            and message.output_item.meta.item_id in unanswered_item_ids
        )
    ]
    return filtered_history, len(unanswered_messages)


def _build_tool_relation_items(chat_history: List[LLMContextMessage]) -> List[ContextItem]:
    """把历史中的模型输出与工具结果映射为共享关系内核输入。"""

    relation_items: List[ContextItem] = []
    for message in chat_history:
        if isinstance(message, ModelOutputContextMessage):
            relation_items.append(message.output_item)
        elif isinstance(message, ToolResultMessage):
            relation_items.append(message.to_context_item(enable_visual_message=False))
    return relation_items


def drop_invalid_tool_turns(
    chat_history: List[LLMContextMessage],
    *,
    pending_call_ids: Set[str] | None = None,
) -> Tuple[List[LLMContextMessage], int]:
    """删除共享 HISTORY 关系内核判定为非法的完整逻辑 turn。"""

    _, relation_report = prune_context_items_for_history(
        _build_tool_relation_items(chat_history),
        pending_call_ids=pending_call_ids or set(),
    )
    invalid_turn_ids = set(relation_report.invalid_turn_ids)
    if not invalid_turn_ids:
        return chat_history, 0

    filtered_history = [
        message
        for message in chat_history
        if _get_logical_turn_id(message) not in invalid_turn_ids
    ]
    return filtered_history, len(chat_history) - len(filtered_history)


def _get_logical_turn_id(message: LLMContextMessage) -> str | None:
    """读取模型输出或工具结果所属的逻辑工具轮次。"""

    if isinstance(message, ModelOutputContextMessage):
        return message.output_item.meta.logical_turn_id
    if isinstance(message, ToolResultMessage):
        return message.logical_turn_id
    return None


def _collect_available_tool_call_ids(chat_history: List[LLMContextMessage]) -> Set[str]:
    """收集仍保留原始 assistant tool_calls 的工具调用 ID。"""

    return {
        tool_call.call_id
        for message in chat_history
        if isinstance(message, ModelOutputContextMessage)
        for tool_call in message.tool_calls
        if tool_call.call_id
    }


def _is_orphan_tool_result_media_message(
    message: LLMContextMessage,
    available_media_owner_ids: Set[str],
) -> bool:
    """判断 tool result 拆分出的媒体消息是否已经失去对应 tool_call。"""

    return isinstance(message, ToolResultMediaMessage) and message.tool_call_id not in available_media_owner_ids


def normalize_tool_result_order(
    chat_history: List[LLMContextMessage],
) -> Tuple[List[LLMContextMessage], int]:
    """把被其他消息隔开的 tool 结果移动到对应 assistant tool_calls 后面。"""

    if not chat_history:
        return chat_history, 0

    consumed_indexes: Set[int] = set()
    normalized_history: List[LLMContextMessage] = []
    moved_count = 0

    for index, message in enumerate(chat_history):
        if index in consumed_indexes:
            continue

        if not isinstance(message, ModelOutputContextMessage):
            normalized_history.append(message)
            continue

        output_indexes: List[int] = []
        cursor = index
        while cursor < len(chat_history) and isinstance(chat_history[cursor], ModelOutputContextMessage):
            if cursor not in consumed_indexes:
                output_indexes.append(cursor)
            cursor += 1

        output_messages = [cast(ModelOutputContextMessage, chat_history[output_index]) for output_index in output_indexes]
        for output_index, output_message in zip(output_indexes, output_messages, strict=True):
            consumed_indexes.add(output_index)
            normalized_history.append(output_message)

        tool_calls = [
            tool_call
            for output_message in output_messages
            for tool_call in output_message.tool_calls
        ]
        appended_tool_result_count = 0
        for tool_call in tool_calls:
            tool_call_id = str(tool_call.call_id or "").strip()
            if not tool_call_id:
                continue

            matching_index = _find_tool_result_index(
                chat_history,
                tool_call_id=tool_call_id,
                start_index=output_indexes[0] + 1,
                consumed_indexes=consumed_indexes,
            )
            if matching_index is None:
                continue

            consumed_indexes.add(matching_index)
            normalized_history.append(chat_history[matching_index])
            expected_index = output_indexes[0] + len(output_indexes) + appended_tool_result_count
            if matching_index != expected_index:
                moved_count += 1
            appended_tool_result_count += 1

    if moved_count <= 0:
        return chat_history, 0
    return normalized_history, moved_count


def _find_tool_result_index(
    chat_history: List[LLMContextMessage],
    *,
    tool_call_id: str,
    start_index: int,
    consumed_indexes: Set[int],
) -> int | None:
    """查找指定 tool_call_id 对应的 tool 结果消息位置。"""

    for index in range(start_index, len(chat_history)):
        if index in consumed_indexes:
            continue
        message = chat_history[index]
        if not isinstance(message, ToolResultMessage):
            continue
        if message.tool_call_id == tool_call_id:
            return index
    return None
