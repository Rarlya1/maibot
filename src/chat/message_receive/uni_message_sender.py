"""AstrBot 发送首段后，逐段计算后续消息的等待时间。"""

from dataclasses import dataclass
from typing import List

from ...config.config import global_config
from ..utils.utils import calculate_typing_time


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
