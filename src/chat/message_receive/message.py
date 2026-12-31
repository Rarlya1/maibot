"""对齐上游 `src/chat/message_receive/message.py` 的消息视图。

上游 `SessionMessage` 是 `maisaka/` 全部场景判断的输入：`message_info.user_info`
提供发送者，`raw_message.components` 提供 @ 与回复对象，`processed_plain_text`
是渲染后的正文。插件把 AstrBot 的 `AstrMessageEvent` 转成同一形状，场景层因此
按上游的写法直接访问字段，不必知道宿主事件的存在。

字段名与上游保持一致：`message_id` / `platform` / `message_info` /
`raw_message` / `processed_plain_text` / `reply_to`。`is_at` / `is_mentioned`
在上游由场景写入，这里同样保留为可写字段。`received_at` 是插件侧补充的接收
时刻，上游用 `timestamp` 承担同一职责。
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from ...common.data_models.message_component_data_model import MessageSequence


@dataclass
class UserInfo:
    """上游 `UserInfo`：发送者身份。"""

    user_id: str
    user_nickname: str
    user_cardname: Optional[str] = None


@dataclass
class GroupInfo:
    """上游 `GroupInfo`：群聊身份，私聊为 `None`。"""

    group_id: str
    group_name: str


@dataclass
class MessageInfo:
    """上游 `MessageInfo`：消息的身份与所属聊天。"""

    user_info: UserInfo
    group_info: Optional[GroupInfo] = None
    additional_config: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SessionMessage:
    """一条进入场景判定的消息。"""

    message_id: str = ""
    platform: str = ""
    message_info: Optional[MessageInfo] = None
    raw_message: MessageSequence = field(default_factory=lambda: MessageSequence([]))
    processed_plain_text: str = ""
    reply_to: Optional[str] = None
    # 场景会写这两个字段：群聊按开关置位，私聊只置 `is_mentioned`
    is_at: bool = False
    is_mentioned: bool = False
    received_at: float = 0.0
    image_paths: List[str] = field(default_factory=list)
    is_bot: bool = False
    session_id: str = ""
    is_notify: bool = False
    bot_user_id: str = ""
    force_reply: bool = False
    # 仅供当前 Maisaka 引用计数器使用，不序列化、不写入数据库。
    _quote_counter_position: Optional[Tuple[object, int]] = field(default=None, init=False, repr=False, compare=False)

    @property
    def sender_id(self) -> str:
        """发送者 ID 的短别名。"""
        return self.message_info.user_info.user_id

    @property
    def sender_name(self) -> str:
        """发送者展示名：群名片优先，其次昵称。"""
        user_info = self.message_info.user_info
        return user_info.user_cardname or user_info.user_nickname

    @property
    def text(self) -> str:
        """正文的短别名：部分调用点只需要文本。"""
        return self.processed_plain_text


__all__ = [
    "GroupInfo",
    "MessageInfo",
    "SessionMessage",
    "UserInfo",
]
