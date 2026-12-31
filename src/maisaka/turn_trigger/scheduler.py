"""Maisaka 消息触发调度。"""

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, List, Sequence
import asyncio

from ...common.logger import get_logger

from .gates import TurnGateResult

if TYPE_CHECKING:
    from ...chat.message_receive.message import SessionMessage
    from ..runtime import ChatRuntime

logger = get_logger("maisaka_turn_scheduler")


class MessageTurnScheduler(ABC):
    """决定外部消息何时进入 Maisaka 内部循环。

    防抖及 wait 唤醒由入站事件处理。退避期间新到的消息先等预处理完成，
    再和本批一起判定；同一份批次交给 Planner 和会话写入。
    """

    def __init__(self, runtime: "ChatRuntime") -> None:
        self._runtime = runtime

    async def schedule_message_turn(self, entries: List[dict]) -> TurnGateResult:
        runtime = self._runtime
        wake_event = runtime._wake
        while True:
            wake_event.clear()
            if runtime.pending:
                entries.extend(await runtime.drain_cached(entries))
            frequency = runtime.scene.effective_reply_frequency(runtime)
            if frequency <= 0:
                return TurnGateResult(decision="wait", detail=f"调度=静默消费 频率={frequency:.3f}")
            messages = [entry["_session_message"] for entry in entries]
            result = self._evaluate_scene(messages, frequency)
            logger.debug(f"{runtime.log_prefix} 回复调度 待处理={len(messages)} {result.detail}")
            if result.decision != "delay":
                return result
            try:
                await asyncio.wait_for(wake_event.wait(), timeout=result.delay_seconds)
            except asyncio.TimeoutError:
                continue

    @abstractmethod
    def _resume_wait_on_message(self) -> bool:
        """处理非快速反应模式的 wait，返回是否继续调度。"""

    @abstractmethod
    def _evaluate_scene(self, messages: Sequence["SessionMessage"], frequency: float) -> TurnGateResult:
        """执行场景专属的消息放行规则。"""

    @abstractmethod
    def record_reply(self) -> None:
        """记录一次成功回复。"""

    @abstractmethod
    def record_cycle_result(self, cycle_end_reason: str) -> None:
        """记录一轮推理结果。"""

    @abstractmethod
    def reset_backoff(self) -> None:
        """强制触发时重置场景退避状态。"""
