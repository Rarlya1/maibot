"""对齐上游 `src/chat/message_receive/` 的事件形态。

上游的 `SessionMessage` 是插件自有的数据类；插件的原始事件是 AstrBot 的
`AstrMessageEvent`，事件对象本身不进入 `maisaka/`，但工具处理器需要它作为
第一个参数，因此这里把宿主类型原样转出，调用方不必知道它来自哪个包。
"""

from astrbot.api.event import AstrMessageEvent

from ...src.chat.message_receive.message import SessionMessage

__all__ = ["AstrMessageEvent", "SessionMessage"]
