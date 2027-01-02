"""图片描述回填：用已缓存的 VLM 描述刷新历史消息里的图片占位。

对齐上游 `src/maisaka/visual/chat_history_refresher.py`，但插件历史存在宿主
conversation 里、正文在入口已定稿，因此不改写宿主历史，只在构造 Planner 请求
时按可靠绑定刷新：消息 id → 图片哈希（按组件顺序）来自入口 `prepare_entry`。
绑定缺失或 `[图片]` 占位与绑定数量不一致时不猜、不填、不重排。

回填形态与 `entries._quoted_image_captions()` / `image_processor` 一致：
占位保持 `[图片]`，描述以 `<image_content>…</image_content>` 在正文末尾追加。
已存在的描述不重复追加；渲染结果只对本次请求生效。
"""

from collections import Counter
from typing import Callable, Dict, List

from ....astrbot_compat.utils.persist import QUOTED_MESSAGE_HEAD
from .message_limiter import IMAGE_CONTENT_CLOSE, IMAGE_CONTENT_OPEN, IMAGE_DESCRIPTION, IMAGE_LIMIT_PLACEHOLDER


def refresh_chat_history_visual_placeholders(
    messages: List[dict],
    bindings: Dict[str, dict],
    describe: Callable[[str], str],
) -> List[dict]:
    """刷新历史 user 消息里的图片描述占位。

    `bindings` 为 `message_id -> {"hashes": [...]}`。`describe(hash)` 返回已缓存
    的描述或空串，本函数不触发模型调用、不修改入参消息。
    """
    chat_history = list(messages)
    for index, message in enumerate(chat_history):
        message_id = message.get("_maibot_message_id")
        if message_id is None:
            continue
        updated = {k: v for k, v in message.items() if k != "_maibot_message_id"}
        chat_history[index] = updated
        if message["role"] != "user":
            continue
        hashes = bindings.get(message_id, {}).get("hashes", [])
        if not hashes:
            continue
        content = message["content"]
        texts = [content] if isinstance(content, str) else [
            block["text"] for part_index, block in enumerate(content)
            if block["type"] == "text" and (not part_index or not block["text"].startswith((QUOTED_MESSAGE_HEAD, "<system_reminder>")))
        ]
        joined = "\n".join(texts)
        if IMAGE_DESCRIPTION.sub("", joined).count(IMAGE_LIMIT_PLACEHOLDER) == len(hashes):
            existing = Counter(IMAGE_DESCRIPTION.findall(joined))
            additions = []
            for digest in hashes:
                description = describe(digest) if digest else ""
                block = f"{IMAGE_CONTENT_OPEN}{description}{IMAGE_CONTENT_CLOSE}"
                if existing[block]:
                    existing[block] -= 1
                elif description:
                    additions.append(block)
            if additions:
                extra = "\n".join(additions)
                updated["content"] = (content + "\n" + extra if isinstance(content, str)
                                      else [*content, {"type": "text", "text": extra}])
    return chat_history
