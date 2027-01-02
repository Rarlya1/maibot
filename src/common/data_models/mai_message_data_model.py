from dataclasses import dataclass, field
from datetime import datetime
from typing import List, Optional
import json

from ..database.database_model import Messages
from ..utils.utils_message import MessageUtils
from . import BaseDatabaseDataModel
from .message_component_data_model import MessageSequence


@dataclass
class UserInfo:
    user_id: str
    user_nickname: str
    user_cardname: Optional[str] = None


@dataclass
class GroupInfo:
    group_id: str
    group_name: str


@dataclass
class MessageInfo:
    user_info: UserInfo
    group_info: Optional[GroupInfo] = None
    additional_config: dict = field(default_factory=dict)


@dataclass
class MaiMessage(BaseDatabaseDataModel[Messages]):
    """宿主消息与上游消息表共用的身份、时间与组件。"""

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
    timestamp: datetime = field(default_factory=datetime.now)
    account_id: Optional[str] = None
    scope: Optional[str] = None
    initialized: bool = False
    is_emoji: bool = False
    is_picture: bool = False
    is_command: bool = False
    reply_frequency: Optional[float] = None

    @classmethod
    def from_db_instance(cls, db_record: "Messages"):
        obj = cls(
            message_id=db_record.message_id,
            timestamp=db_record.timestamp,
            platform=db_record.platform,
            received_at=db_record.received_at.timestamp() if db_record.received_at else 0.0,
        )

        user_info = UserInfo(db_record.user_id, db_record.user_nickname, db_record.user_cardname)
        # 部分平台（如 QQ 官方机器人）不提供群名，群名为空不能让群消息退化成私聊。
        if db_record.group_id:
            group_info = GroupInfo(db_record.group_id, db_record.group_name or "")
        else:
            group_info = None

        obj.message_info = MessageInfo(
            user_info=user_info,
            group_info=group_info,
            additional_config=json.loads(db_record.additional_config) if db_record.additional_config else {},
        )
        obj.initialized = True
        obj.account_id = db_record.account_id
        obj.bot_user_id = db_record.account_id or ""
        obj.is_bot = bool(obj.bot_user_id and obj.bot_user_id == db_record.user_id)
        obj.scope = db_record.scope
        obj.is_mentioned = db_record.is_mentioned
        obj.is_at = db_record.is_at
        obj.is_emoji = db_record.is_emoji
        obj.is_picture = db_record.is_picture
        obj.is_command = db_record.is_command
        obj.is_notify = db_record.is_notify
        obj.reply_to = db_record.reply_to
        obj.reply_frequency = db_record.reply_frequency
        obj.session_id = db_record.session_id
        obj.processed_plain_text = db_record.processed_plain_text or ""
        obj.raw_message = MessageUtils.from_db_record_msg_to_MaiSeq(db_record.raw_content)
        return obj

    def to_db_instance(self) -> Messages:
        additional_config = (
            json.dumps(self.message_info.additional_config) if self.message_info.additional_config else None
        )
        return Messages(
            message_id=self.message_id,
            timestamp=self.timestamp,
            received_at=datetime.fromtimestamp(self.received_at) if self.received_at and not self.is_bot else None,
            platform=self.platform,
            account_id=self.account_id,
            scope=self.scope,
            user_id=self.message_info.user_info.user_id,
            user_nickname=self.message_info.user_info.user_nickname,
            user_cardname=self.message_info.user_info.user_cardname,
            group_id=self.message_info.group_info.group_id if self.message_info.group_info else None,
            group_name=self.message_info.group_info.group_name if self.message_info.group_info else None,
            is_mentioned=self.is_mentioned,
            is_at=self.is_at,
            session_id=self.session_id,
            reply_to=self.reply_to,
            is_emoji=self.is_emoji,
            is_picture=self.is_picture,
            is_command=self.is_command,
            is_notify=self.is_notify,
            raw_content=MessageUtils.from_MaiSeq_to_db_record_msg(self.raw_message),
            processed_plain_text=self.processed_plain_text,
            additional_config=additional_config,
            reply_frequency=self.reply_frequency,
        )
