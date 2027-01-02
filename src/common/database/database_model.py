"""对齐上游 `src/common/database/database_model.py`：本插件用到的 ORM 模型。

- `chat_sessions` 平台会话、昵称、群名和活动时间。
- `mai_messages` 按设置保存的入站消息及有平台回执的出站文字。
- `images`     图片与表情包。上游把 image 与 emoji 同表，用 `image_type` 区分。
- `binary_data` 二进制资源。插件暂不写入，保留模型使 `images` 的外键语义完整。
- `expressions` 表达方式。
- `jargons`    黑话词条。
- `person_info` 会话内人物昵称、群名片与画像资料。

与上游的差异：上游 `expression` 用 `content_list`（JSON）存多种表达，
插件沿用上游 `Expression` 的字段名与类型，写入时把单条 `style` 序列化成
单元素 JSON 数组，读取时取回该元素。
"""

from datetime import datetime
from enum import Enum
from typing import Optional

from sqlalchemy import Column, DateTime, Enum as SQLEnum, Float, Index, LargeBinary, String, Text
from sqlalchemy.orm import registry
from sqlmodel import Field, SQLModel

# 独立的 registry：`SQLModel.metadata` 是整个进程共享的全局对象，插件重载时
# `sys.modules` 里的 `maibot.*` 会被清掉，但 sqlmodel 的全局 metadata 不受影响，
# 于是第二次定义 `images` 就会抛 InvalidRequestError（Table already defined）。
# 把本模块的表挂到自己的 registry 上，重载时随模块一起重建。
DB_REGISTRY = registry()


class DBModel(SQLModel, registry=DB_REGISTRY):
    """本插件 ORM 模型的基类，表定义落在 `DB_REGISTRY.metadata`。"""


class ImageType(str, Enum):
    EMOJI = "emoji"
    IMAGE = "image"


class ModifiedBy(str, Enum):
    AI = "AI"
    USER = "USER"


class JargonCreatedBy(str, Enum):
    AI = "AI"
    MANUAL = "MANUAL"


class Messages(DBModel, table=True):
    __tablename__ = "mai_messages"  # type: ignore
    __table_args__ = (
        Index("ix_mai_messages_platform_message_id", "platform", "message_id"),
        Index("uq_mai_messages_session_message", "platform", "session_id", "message_id", unique=True),
    )

    id: Optional[int] = Field(default=None, primary_key=True)  # 自增主键

    # 消息元数据
    message_id: str = Field(index=True, max_length=255)  # 消息id
    timestamp: datetime = Field(sa_column=Column(DateTime))  # 上游消息时间，保留原始精度
    received_at: Optional[datetime] = Field(default=None, sa_column=Column(DateTime, nullable=True, index=True))
    # 主程序实际接收时间，保留微秒；旧消息与出站消息不补造接收时间。
    platform: str = Field(index=True, max_length=100)  # 顶层平台字段
    account_id: Optional[str] = Field(default=None, max_length=255, nullable=True)  # 机器人账号归属
    scope: Optional[str] = Field(default=None, max_length=255, nullable=True)  # 路由作用域
    # 消息发送者信息
    user_id: str = Field(index=True, max_length=255)  # 发送者用户id
    user_nickname: str = Field(index=True, max_length=255)  # 发送者昵称
    user_cardname: Optional[str] = Field(default=None, max_length=255, nullable=True)  # 发送者备注名
    # 群聊信息（如果有）
    group_id: Optional[str] = Field(index=True, default=None, max_length=255, nullable=True)  # 群组id
    group_name: Optional[str] = Field(default=None, max_length=255, nullable=True)  # 群组名称
    # 被提及/at字段
    is_mentioned: bool = Field(default=False)  # 被提及
    is_at: bool = Field(default=False)  # 被at

    # 消息内部元数据
    session_id: str = Field(index=True, max_length=255)  # 聊天会话id
    reply_to: Optional[str] = Field(default=None, max_length=255, nullable=True)  # 回复的消息id
    is_emoji: bool = Field(default=False)  # 是否为表情包消息
    is_picture: bool = Field(default=False)  # 是否为图片消息
    is_command: bool = Field(default=False)  # 是否为命令
    is_notify: bool = Field(default=False)  # 是否为通知消息

    # 消息内容
    raw_content: bytes = Field(sa_column=Column(LargeBinary))  # msgpack后的原始消息内容
    processed_plain_text: Optional[str] = Field(default=None)  # 平面化处理后的纯文本消息

    # 其他配置
    additional_config: Optional[str] = Field(default=None)  # 额外配置，JSON格式存储
    reply_frequency: Optional[float] = Field(default=None, sa_column=Column(Float, nullable=True))
    # 消息发生时当前会话的生效回复频率；无法解析时为空


class ChatSession(DBModel, table=True):
    """存储聊天会话的模型"""

    __tablename__ = "chat_sessions"  # type: ignore

    id: Optional[int] = Field(default=None, primary_key=True)  # 自增主键

    session_id: str = Field(unique=True, index=True, max_length=255)  # 聊天会话ID

    created_timestamp: datetime = Field(
        default_factory=datetime.now, sa_column=Column(DateTime, index=True)
    )  # 创建时间
    last_active_timestamp: Optional[datetime] = Field(
        default_factory=datetime.now, sa_column=Column(DateTime, index=True)
    )  # 最后活跃时间

    # 身份元数据
    user_id: Optional[str] = Field(index=True, max_length=255, nullable=True)  # 用户ID
    user_nickname: Optional[str] = Field(default=None, max_length=255, nullable=True)  # 私聊用户昵称
    user_cardname: Optional[str] = Field(default=None, max_length=255, nullable=True)  # 私聊用户群名片/备注
    group_id: Optional[str] = Field(index=True, default=None, max_length=255, nullable=True)  # 群组id
    group_name: Optional[str] = Field(default=None, max_length=255, nullable=True)  # 群组名称
    platform: str = Field(index=True, max_length=100)  # 会话所在平台
    account_id: Optional[str] = Field(default=None, index=True, max_length=255, nullable=True)  # 平台账号 ID
    scope: Optional[str] = Field(default=None, index=True, max_length=255, nullable=True)  # 路由作用域


class Images(DBModel, table=True):
    """用于同时存储表情包和图片的数据库模型。"""

    __tablename__ = "images"  # type: ignore

    id: Optional[int] = Field(default=None, primary_key=True)  # 自增主键

    # 元信息
    image_hash: str = Field(index=True, max_length=255)  # 图片哈希，使用sha256哈希值，亦作为图片唯一ID
    description: str  # 图片的描述
    full_path: str = Field(max_length=1024)  # 项目内相对路径 (包括文件名)
    image_type: ImageType = Field(sa_column=Column(SQLEnum(ImageType)), default=ImageType.EMOJI)
    """图片类型，例如 'emoji' 或 'image'"""

    query_count: int = Field(default=0)  # 被查询次数
    is_registered: bool = Field(default=False)  # 是否已经注册
    is_banned: bool = Field(default=False)  # 被手动禁用

    no_file_flag: bool = Field(default=False)  # 文件不存在标记，如果为True表示文件已经不存在，仅保留描述字段

    record_time: datetime = Field(
        default_factory=datetime.now, sa_column=Column(DateTime, index=True)
    )  # 记录时间（数据库记录被创建的时间）
    register_time: Optional[datetime] = Field(
        default=None, sa_column=Column(DateTime, nullable=True)
    )  # 注册时间（被注册为可用表情包的时间）
    last_used_time: Optional[datetime] = Field(default=None, sa_column=Column(DateTime, nullable=True))  # 上次使用时间

    vlm_processed: bool = Field(default=False)  # 是否已经过VLM处理


class BinaryData(DBModel, table=True):
    """存储二进制数据的模型。"""

    __tablename__ = "binary_data"  # type: ignore

    id: Optional[int] = Field(default=None, primary_key=True)  # 自增主键

    data_hash: str = Field(index=True, max_length=255)  # 数据哈希，使用sha256哈希值，亦作为数据唯一ID
    full_path: str = Field(max_length=1024)  # 文件的完整路径 (包括文件名)


class Expression(DBModel, table=True):
    """用于存储表达方式的模型。"""

    __tablename__ = "expressions"  # type: ignore

    id: Optional[int] = Field(default=None, primary_key=True)  # 自增主键

    situation: str = Field(index=True, max_length=255)  # 情景
    style: str = Field(index=True, max_length=255)  # 风格

    content_list: str  # 内容列表，JSON格式存储
    count: int = Field(default=0)  # 使用次数
    last_active_time: datetime = Field(
        default_factory=datetime.now, sa_column=Column(DateTime, index=True)
    )  # 上次使用时间
    create_time: datetime = Field(default_factory=datetime.now, sa_column=Column(DateTime))  # 创建时间
    session_id: Optional[str] = Field(default=None, max_length=255, nullable=True)  # 会话ID，区分是否为全局表达方式

    checked: bool = Field(default=False)  # 是否已经通过人工审核
    modified_by: Optional[ModifiedBy] = Field(
        default=None, sa_column=Column(SQLEnum(ModifiedBy), nullable=True)
    )  # 最后修改者，标记用户或AI，为空表示暂无修改来源


class Jargon(DBModel, table=True):
    """存黑话的模型。"""

    __tablename__ = "jargons"  # type: ignore

    id: Optional[int] = Field(default=None, primary_key=True)  # 自增主键

    content: str = Field(index=True, max_length=255)  # 黑话内容
    evidence_messages: Optional[str] = Field(
        default=None, sa_column=Column(Text, nullable=True)
    )  # 黑话证据消息引用，格式为[[{"platform": "...", "message_id": "..."}]]

    meaning: str = Field(sa_column=Column(Text, nullable=False))  # 黑话含义
    session_id_dict: str = Field(
        default=r"{}", sa_column=Column(Text, nullable=False)
    )  # 会话ID列表，格式为{"session_id": session_count, ...}

    count: int = Field(default=0)  # 使用次数
    is_jargon: Optional[bool] = Field(default=False)  # 是否为黑话，False表示为无黑话
    is_complete: bool = Field(default=False)  # 是否为已经完成全部推断（count > 100后不再推断）
    is_global: bool = Field(default=False)  # 是否为全局黑话（独立于session_id_dict）
    last_inference_count: int = Field(default=0)  # 上一次进行推断时的count值，用于判断是否需要重新推断
    created_by: JargonCreatedBy = Field(
        default=JargonCreatedBy.AI,
        sa_column=Column(String(6), nullable=False),
    )  # 创建来源，AI 表示自动学习，MANUAL 表示手动创建
    created_timestamp: datetime = Field(default_factory=datetime.now, sa_column=Column(DateTime, index=True))
    updated_timestamp: datetime = Field(default_factory=datetime.now, sa_column=Column(DateTime, index=True))


# 运行期索引：与上游 `ensure_runtime_performance_indexes()` 中与黑话相关的两条一致。
# 上游依赖它让「按出现次数取前 N 条」走索引而不是全表排序。
Index(
    "ix_jargons_status_count_id",
    Jargon.__table__.c.is_jargon,
    Jargon.__table__.c.count.desc(),
    Jargon.__table__.c.id.desc(),
)
Index(
    "ix_jargons_complete_count_id",
    Jargon.__table__.c.is_complete,
    Jargon.__table__.c.count.desc(),
    Jargon.__table__.c.id.desc(),
)

__all__ = [
    "BinaryData",
    "Expression",
    "ImageType",
    "Images",
    "Jargon",
    "JargonCreatedBy",
    "ModifiedBy",
]


class PersonInfo(DBModel, table=True):
    """存储个人信息的模型"""

    __tablename__ = "person_info"  # type: ignore

    id: Optional[int] = Field(default=None, primary_key=True)  # 自增主键

    is_known: bool = Field(default=False)  # 是否为已知人
    person_id: str = Field(unique=True, index=True, max_length=255)  # 人员ID
    person_name: Optional[str] = Field(default=None, max_length=255, nullable=True)  # 人员名称
    name_reason: Optional[str] = Field(default=None, nullable=True)  # 名称原因

    # 身份元数据
    platform: str = Field(index=True, max_length=100)  # 平台名称
    user_id: str = Field(index=True, max_length=255)  # 用户ID
    user_nickname: str = Field(index=True, max_length=255)  # 用户昵称
    group_cardname: Optional[str] = Field(
        default=None, nullable=True
    )  # 群昵称 (JSON, [{"group_id": str, "group_cardname": str}])

    # 印象
    memory_points: Optional[str] = Field(default=None, nullable=True)  # 记忆要点，JSON格式存储

    # 认识次数和时间
    know_counts: int = Field(default=0)  # 认识次数
    first_known_time: Optional[datetime] = Field(
        default=None, sa_column=Column(DateTime, nullable=True)
    )  # 首次认识时间
    last_known_time: Optional[datetime] = Field(default=None, sa_column=Column(DateTime, nullable=True))  # 最后认识时间
