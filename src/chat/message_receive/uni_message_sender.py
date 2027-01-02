"""AstrBot 发送首段后，逐段计算后续消息的等待时间并统一发送。"""

from astrbot.api.event import AstrMessageEvent, MessageChain
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, List

import asyncio

from ....astrbot_compat.utils.sent_messages import record_send_result
from ...common.async_work import run_sync_work
from ...common.logger import get_logger
from ...config.config import global_config
from ..utils.utils import calculate_typing_time
from .message import SessionMessage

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


async def send_prepared_message_to_platform(
    event: AstrMessageEvent,
    message: MessageChain,
    show_log: bool = True,
) -> bool:
    """发送一条已完成预处理的消息到底层平台，并记录发送回执。

    Args:
        event: 当前 AstrBot 消息事件。
        message: 已完成装饰的消息链。
        show_log: 是否输出发送成功日志。

    Returns:
        bool: 发送成功时返回 ``True``。
    """
    results = event.get_extra().setdefault("planner_send_results", [])
    before = len(results)

    try:
        response = await event.send(message)
    except Exception:
        if len(results) == before:
            record_send_result(event, message, False)
        raise

    if len(results) == before:
        record_send_result(event, message, response)
    if not results[-1]["success"]:
        return False
    if show_log:
        logger.debug(f"消息发送成功，session_id={event.unified_msg_origin}")
    return True


class UniversalMessageSender:
    """AstrBot 事件的底层发送器。"""

    def __init__(self, host: "MaiBot") -> None:
        self.host = host

    async def store_sent_message(self, event: AstrMessageEvent, message: SessionMessage) -> None:
        """首段和补发段共用回执；不把内部编号当作平台的引用目标。"""
        results = event.get_extra("planner_send_results")
        if not results or not results[-1]["success"] or not results[-1]["message_id"]:
            return
        message.platform_message_id = results[-1]["message_id"]
        if not self.host.memory_config["memory_store_messages"] or not message.processed_plain_text:
            return
        origin = event.get_extra("maibot_session_message")
        if not origin or origin.is_notify or not self.host.memory_scope.allowed(message.session_id, origin.sender_id):
            return
        record = replace(
            message, platform=origin.platform, account_id=origin.account_id, bot_user_id=origin.bot_user_id,
            message_info=replace(message.message_info, group_info=origin.message_info.group_info),
        )
        record.platform_message_id = message.platform_message_id
        await run_sync_work(record.store_message_to_db)

    async def send_message(
        self,
        event: AstrMessageEvent,
        message: MessageChain,
        delay: float = 0.0,
        show_log: bool = True,
    ) -> bool:
        """通过 AstrBot 事件发送一条消息。

        Args:
            event: 当前 AstrBot 消息事件。
            message: 待发送的消息链。
            delay: 发送前模拟打字等待的秒数。
            show_log: 是否输出发送成功日志。

        Returns:
            bool: 发送成功时返回 ``True``。
        """
        if event.get_extra("planner_send_failed"):
            return False

        if delay > 0:
            await asyncio.sleep(delay)

        if event.get_extra("agent_stop_requested"):
            record_send_result(event, message, False)
            return False

        return await send_prepared_message_to_platform(event, message, show_log=show_log)
