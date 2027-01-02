from astrbot.api.event import AstrMessageEvent, MessageChain
from astrbot.api.message_components import At, Image, Plain, Reply
from dataclasses import dataclass
from typing import TYPE_CHECKING, List, Optional
import asyncio
import time
import uuid

from ....astrbot_compat.event.person_view import message_components
from ....astrbot_compat.utils.sent_messages import record_send_result
from ...common.data_models.message_component_data_model import (
    AtComponent,
    EmojiComponent,
    ImageComponent,
    MessageSequence,
    ReplyComponent,
    TextComponent,
)
from ...common.logger import get_logger
from ...config.config import global_config
from ..utils.utils import calculate_typing_time
from .message import MessageInfo, SessionMessage, UserInfo

if TYPE_CHECKING:
    from ....main import MaiBot

logger = get_logger("sender")


@dataclass
class SendingPace:
    """一段待发消息的等待时长。

    `delay` 是该段发出前的等待秒数，`chunk` 是紧跟着要发出的文本。
    """

    chunk: str
    delay: float


def plan_chunk_pace(chunks: List[str]) -> List[SendingPace]:
    """把待补发的分句摊成逐段的等待清单。

    入参只含**后续**各段：首段已由核心发出，不在这里计时。`typing_speed > 0`
    时按字数算，否则用固定间隔。二者不叠加：叠加会让「每段等 0.8 秒」与
    「按字数等」互相放大，长句要等很久。
    """
    typing_speed = global_config.response_post_process.typing_speed
    interval = global_config.response_splitter.splitter_interval
    return [
        SendingPace(
            chunk=chunk,
            delay=(
                calculate_typing_time(chunk)
                if typing_speed > 0
                else interval
            ),
        )
        for chunk in chunks
    ]


async def _send_message(
    message: SessionMessage, *, event: AstrMessageEvent, chain: MessageChain, show_log: bool = True,
) -> bool:
    """执行统一的消息发送流程。

    AstrBot 已按会话绑定平台适配器。OneBot 逐次记录底层回执，其余适配器取
    event.send 的返回值。一次调用只走一条发送链，避免失败后重复投递。

    Args:
        message: 待发送的内部会话消息。
        event: 当前宿主事件。
        chain: 已完成引用及媒体转换的消息链。
        show_log: 是否输出发送成功日志。

    Returns:
        bool: 是否最终发送成功。
    """
    if message.session_id != event.unified_msg_origin:
        raise ValueError("出站消息与 AstrBot 事件的会话不一致")
    results = event.get_extra().setdefault("planner_send_results", [])
    before = len(results)
    if event.get_extra("agent_stop_requested"):
        record_send_result(event, chain, False)
        return False

    try:
        response = await event.send(chain)
        if len(results) == before:
            record_send_result(event, chain, response)
        receipts = results[before:]
        if not all(item["success"] for item in receipts):
            return False
        if show_log:
            logger.debug(f"已将消息 {message.message_id} 发往平台 {message.platform}")
        return True
    except Exception:
        if len(results) == before:
            record_send_result(event, chain, False)
        raise


async def send_prepared_message_to_platform(
    message: SessionMessage, show_log: bool = True, *, event: AstrMessageEvent, chain: Optional[MessageChain] = None,
) -> bool:
    """发送一条已完成预处理的消息到底层平台。

    Args:
        message: 已经完成回复组件注入、文本处理等预处理的消息对象。
        show_log: 是否输出发送成功日志。
        event: 持有目标平台的宿主事件。
        chain: 已装饰的宿主消息链。存在时保留其渲染和媒体属性。

    Returns:
        bool: 发送成功时返回 ``True``。
    """
    if chain is None:
        parts = []
        for component in message.raw_message.components:
            if isinstance(component, TextComponent):
                parts.append(Plain(component.text))
            elif isinstance(component, AtComponent):
                parts.append(At(qq=component.target_user_id, name=component.target_user_nickname))
            elif isinstance(component, ReplyComponent):
                parts.append(Reply(id=component.target_message_id))
            elif isinstance(component, (ImageComponent, EmojiComponent)):
                if isinstance(component, ImageComponent):
                    await component.load_image_binary()
                else:
                    await component.load_emoji_binary()
                parts.append(Image.fromBytes(component.binary_data))
            else:
                raise TypeError(f"需要提供宿主消息链才能发送 {type(component).__name__}")
        chain = MessageChain(parts)
    if not chain.chain:
        raise ValueError("不能发送空消息链")
    return await _send_message(message, event=event, chain=chain, show_log=show_log)


class UniversalMessageSender:
    """会话消息预处理、平台发送与回执存储。"""

    def __init__(self, host: "MaiBot") -> None:
        """初始化统一消息发送器。"""
        self.host = host

    def prepare_message(self, event: AstrMessageEvent, chain: MessageChain) -> SessionMessage:
        """将首段或补发段转换成独立出站消息；发送者始终为机器人自身。"""
        account_id = str(event.get_self_id() or "bot")
        origin = event.get_extra("maibot_session_message")
        group_info = origin.message_info.group_info if isinstance(origin, SessionMessage) else None
        components = message_components(chain.chain)
        message = SessionMessage(
            message_id="sent:" + uuid.uuid4().hex,
            session_id=event.unified_msg_origin,
            platform=str(event.get_platform_name()),
            account_id=account_id,
            bot_user_id=account_id,
            message_info=MessageInfo(UserInfo(account_id, global_config.bot.nickname), group_info),
            raw_message=MessageSequence(components),
            processed_plain_text="".join(part.text for part in components if isinstance(part, TextComponent)).strip(),
            received_at=time.time(), is_bot=True,
        )
        for component in components:
            if isinstance(component, ReplyComponent):
                message.reply_to = component.target_message_id
            elif isinstance(component, ImageComponent):
                message.is_picture = True
            elif isinstance(component, EmojiComponent):
                message.is_emoji = True
        return message

    async def send_message(
        self,
        message: "SessionMessage",
        typing: bool = False,
        set_reply: bool = False,
        reply_message_id: Optional[str] = None,
        storage_message: bool = True,
        show_log: bool = True,
        *,
        event: AstrMessageEvent,
        chain: Optional[MessageChain] = None,
        delay: float = 0.0,
    ) -> bool:
        """通过 AstrBot 发送并存储一条消息。

        Args:
            message: 待发送的内部消息对象。
            typing: 是否模拟打字等待。
            set_reply: 是否构建引用回复消息。
            reply_message_id: 被引用消息的 ID。
            storage_message: 是否在发送成功后写入数据库。
            show_log: 是否输出发送日志。
            event: 当前会话的宿主事件。
            chain: 宿主已装饰消息链，不重复渲染。
            delay: 上层已计算好的分段等待时间，不与模拟打字叠加。

        Returns:
            bool: 发送成功时返回 ``True``。
        """
        if not message.message_id:
            logger.error("消息缺少 message_id，无法发送")
            raise ValueError("消息缺少 message_id，无法发送")

        if event.get_extra("planner_send_failed"):
            return False
        if message.platform_message_id:
            raise ValueError("不能再次投递已确认回执的消息")
        if message.session_id != event.unified_msg_origin or not message.is_bot:
            raise ValueError("只能发送当前会话的机器人消息")
        chat_id = message.session_id
        message_id = message.message_id

        try:
            if set_reply:
                if not reply_message_id:
                    raise ValueError("set_reply=True 时必须提供 reply_message_id")
                existing_replies = [
                    part.target_message_id for part in message.raw_message.components if isinstance(part, ReplyComponent)
                ]
                if existing_replies and existing_replies != [reply_message_id]:
                    raise ValueError("消息已有不同的引用目标")
                message.reply_to = reply_message_id
                if not existing_replies:
                    message.raw_message.components.insert(0, ReplyComponent(reply_message_id))
                if chain is not None:
                    targets = [str(part.id) for part in chain.chain if isinstance(part, Reply)]
                    if targets and targets != [reply_message_id]:
                        raise ValueError("宿主消息链已有不同的引用目标")
                    if not targets:
                        chain = chain.derive([Reply(id=reply_message_id), *chain.chain])

            await message.process(enable_heavy_media_analysis=False, enable_voice_transcription=False)

            if typing:
                typing_time = calculate_typing_time(
                    input_string=message.processed_plain_text,
                    is_emoji=message.is_emoji,
                    is_image=message.is_picture,
                )
                await asyncio.sleep(typing_time)
            elif delay > 0:
                await asyncio.sleep(delay)

            results = event.get_extra().setdefault("planner_send_results", [])
            before = len(results)
            sent_msg = await send_prepared_message_to_platform(message, show_log=show_log, event=event, chain=chain)
            if not sent_msg:
                return False

            message.received_at = time.time()
            # 平台若把一次调用拆成多条，不能将整段原文关联到最后一条。
            if len(results) == before + 1:
                await self.host.echo_message_process(
                    results[before], message=message, event=event, storage_message=storage_message,
                )

            return sent_msg

        except Exception as e:
            logger.error(f"[{chat_id}] 处理或存储消息 {message_id} 时出错: {e}")
            raise
