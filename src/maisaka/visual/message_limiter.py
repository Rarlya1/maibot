"""多模态消息图片数量限制工具。"""

from collections import Counter
from dataclasses import replace
from typing import AbstractSet, List, Sequence, Set, Tuple, TypeVar
import re

from ...llm_models.payload_content.context_item import (
    AssistantMessageItem,
    ContextContentPart,
    ContextImagePart,
    ContextItem,
    ContextTextPart,
    SystemMessageItem,
    UserMessageItem,
)

IMAGE_LIMIT_PLACEHOLDER = "[图片]"
IMAGE_CONTENT_OPEN = "<image_content>"
IMAGE_CONTENT_CLOSE = "</image_content>"
IMAGE_DESCRIPTION = re.compile(f"{IMAGE_CONTENT_OPEN}.*?{IMAGE_CONTENT_CLOSE}", re.DOTALL)
Message = TypeVar("Message", ContextItem, dict)


def limit_latest_images_in_messages(
    messages: Sequence[Message],
    *,
    max_image_num: int,
    placeholder: str = IMAGE_LIMIT_PLACEHOLDER,
    preserved_item_ids: AbstractSet[str] = frozenset(),
) -> List[Message]:
    """限制 prompt 中的图片数量，只保留最新的图片。

    超出数量的旧图片会被替换为文本占位，避免多模态模型收到过多图片。
    固定工具选择图不占普通图片配额，也不改写，保证历史前缀和选择编号保持稳定。
    宿主在正文里保留 [图片]，每个 <image_content> 描述与原生图片各占一个位置。
    """

    normalized_limit = max(0, int(max_image_num))
    image_positions: List[Tuple[int, int]] = []
    for message_index, message in enumerate(messages):
        if isinstance(message, dict):
            if message["role"] not in {"system", "user", "assistant"} or message.get("item_id") in preserved_item_ids:
                continue
            content = message.get("content")
            if not content:
                continue
            parts = [{"type": "text", "text": content}] if isinstance(content, str) else content
            for part_index, part in enumerate(parts):
                if part["type"] == "image_url":
                    image_positions.append((message_index, part_index))
                elif part["type"] == "text":
                    image_positions.extend((message_index, part_index) for _ in IMAGE_DESCRIPTION.finditer(part["text"]))
            continue
        if message.meta.item_id in preserved_item_ids:
            continue
        if not isinstance(message, (SystemMessageItem, UserMessageItem, AssistantMessageItem)):
            continue
        for part_index, part in enumerate(message.parts):
            if isinstance(part, ContextImagePart):
                image_positions.append((message_index, part_index))

    if len(image_positions) <= normalized_limit:
        return list(messages)

    keep_positions: Set[Tuple[int, int]] = set(image_positions[-normalized_limit:]) if normalized_limit > 0 else set()
    # 同一文本块可含多张图片，按出现顺序只去掉超额的前几项。
    removed = Counter(image_positions[:len(image_positions) - normalized_limit])
    changed_messages = {index for index, _ in removed}
    limited_messages: List[Message] = []
    for message_index, message in enumerate(messages):
        if isinstance(message, dict):
            if message_index not in changed_messages:
                limited_messages.append(message)
                continue
            content = message["content"]
            if isinstance(content, str):
                text = IMAGE_DESCRIPTION.sub("", content, count=removed[message_index, 0]).rstrip("\n")
                limited_messages.append({**message, "content": text or placeholder})
                continue
            blocks = []
            for part_index, part in enumerate(content):
                count = removed[message_index, part_index]
                if not count:
                    blocks.append(part)
                elif part["type"] == "image_url":
                    if placeholder not in content[0].get("text", ""):
                        blocks.append({"type": "text", "text": placeholder})
                else:
                    text = IMAGE_DESCRIPTION.sub("", part["text"], count=count).rstrip("\n")
                    if text.strip():
                        blocks.append({**part, "text": text})
            limited_messages.append({**message, "content": blocks or [{"type": "text", "text": placeholder}]})
            continue
        if message.meta.item_id in preserved_item_ids:
            limited_messages.append(message)
            continue
        if not isinstance(message, (SystemMessageItem, UserMessageItem, AssistantMessageItem)):
            limited_messages.append(message)
            continue
        limited_parts: List[ContextContentPart] = []
        for part_index, part in enumerate(message.parts):
            if isinstance(part, ContextImagePart) and (message_index, part_index) not in keep_positions:
                limited_parts.append(ContextTextPart(placeholder))
                continue
            limited_parts.append(part)

        if tuple(limited_parts) == message.parts:
            limited_messages.append(message)
        elif isinstance(message, AssistantMessageItem):
            limited_messages.append(replace(message, parts=tuple(limited_parts), replay=None))
        else:
            limited_messages.append(replace(message, parts=tuple(limited_parts)))

    return limited_messages
