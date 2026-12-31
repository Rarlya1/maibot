"""从原始消息组件读取类型和文字长度，避免把识图描述当作用户文字。"""

from astrbot.api.event import AstrMessageEvent
from astrbot.api.message_components import Plain
from typing import Tuple


def get_message_shape(message: AstrMessageEvent) -> Tuple[int, int]:
    components = message.get_messages()
    names = {component.type.value.lower() for component in components}
    text = "".join(component.text for component in components if isinstance(component, Plain)).strip()
    kind = (
        1
        if "image" in names
        else 2
        if "face" in names
        else 3
        if names & {"record", "forward", "node", "nodes", "file", "video"}
        else 0
    )
    return kind, len(text)
