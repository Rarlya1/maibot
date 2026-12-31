"""Maisaka 消息触发门控。"""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Sequence, Set, Tuple
import time

from ...chat.message_receive.message import SessionMessage

from .dynamic_gate import DynamicReplyGate
from .reply_likelihood import (
    DEFAULT_SECONDS_SINCE_BOT_MESSAGE,
    ReplyLikelihoodInput,
    estimate_reply_probability,
    summarize_pending_texts,
)

if TYPE_CHECKING:
    from ..runtime import ChatRuntime


TurnGateDecision = Literal["trigger", "wait", "delay"]
RECENT_PRESENCE_WINDOW_SECONDS = 300.0
"""统计近期消息量与麦麦发言占比的时间窗口。"""


@dataclass(frozen=True)
class TurnGateResult:
    """单个触发门控的判定结果。"""

    decision: TurnGateDecision
    detail: str
    delay_seconds: float = 0.0

    @property
    def should_trigger(self) -> bool:
        return self.decision == "trigger"


class DynamicReplyTurnGate:
    """按估计的 reply 概率与回复频率动态决定是否进入 Planner。"""

    def __init__(self, runtime: "ChatRuntime") -> None:
        self._runtime = runtime
        self._gate = DynamicReplyGate()
        self._round_message_ids: Set[str] = set()
        """当前虚拟轮次内已到达的外部消息 ID。"""

    def record_reply(self) -> None:
        """记录 Planner 实际调用了一次 reply。"""

        self._gate.record_reply(time.time())

    def record_forced_turn(self, pending_messages: Sequence[SessionMessage]) -> None:
        """@ 强制触发时，把这批消息计入预计回复数；同一批消息只计一次。"""

        if self._gate.take_uncounted_message_ids([message.message_id for message in pending_messages]):
            self._gate.record_forced_turn(time.time())

    def evaluate(
        self,
        *,
        pending_messages: Sequence[SessionMessage],
        frequency: float,
    ) -> TurnGateResult:
        """返回动态门控的触发判定。"""

        if not pending_messages:
            return TurnGateResult(decision="wait", detail="没有新的外部消息 判定=等待更多消息")
        now = time.time()
        new_message_ids = set(
            self._gate.take_uncounted_message_ids([message.message_id for message in pending_messages])
        )
        if new_message_ids:
            # 预计回复数按虚拟轮次计：只用本轮次内到达的消息估计，被门控拦下而积压的旧消息不重复计入
            if not self._gate.is_round_open(now):
                self._round_message_ids = set()
            self._round_message_ids |= new_message_ids
            round_messages = [message for message in pending_messages if message.message_id in self._round_message_ids]
            self._gate.record_proactive_demand(
                estimate_reply_probability(
                    self._build_likelihood_input(round_messages, now)
                ),
                now,
            )

        likelihood_input = self._build_likelihood_input(pending_messages, now)
        probability = estimate_reply_probability(likelihood_input)
        gate_decision = self._gate.evaluate(probability, frequency, now)
        if gate_decision.should_trigger:
            self._gate.close_round()
        decision_label = "进入Planner" if gate_decision.should_trigger else "等待更多消息"
        return TurnGateResult(
            decision="trigger" if gate_decision.should_trigger else "wait",
            detail=(
                f"动态门控: {gate_decision.detail} 判定={decision_label} | "
                f"待判消息数={likelihood_input.pending_count} 问号={int(likelihood_input.has_question_mark)} "
                f"仅占位={int(likelihood_input.placeholder_only)} 只@别人={int(likelihood_input.at_other)} "
                f"| 发言占比={likelihood_input.recent_self_ratio:.2f} "
                f"近期消息={likelihood_input.recent_message_count} "
                f"距上次发言={likelihood_input.seconds_since_bot_message:.0f}s"
            ),
        )

    def _build_likelihood_input(
        self,
        messages: Sequence[SessionMessage],
        now: float,
    ) -> ReplyLikelihoodInput:
        """按当前 runtime 快照为一批外部消息构造概率函数的输入。"""

        texts = [(message.processed_plain_text or "") for message in messages]
        at_other, has_question_mark, placeholder_only = summarize_pending_texts(
            texts,
            has_at_bot=any(message.is_at for message in messages),
        )
        # 入站准备完成就计入活跃度，待处理批次已包含在快照内，不重复累加。
        recent_self_count, recent_message_count, seconds_since_bot = self._summarize_recent_history(now)
        return ReplyLikelihoodInput(
            mention_bot=any(message.is_mentioned for message in messages),
            at_other=at_other,
            has_question_mark=has_question_mark,
            placeholder_only=placeholder_only,
            recent_self_ratio=recent_self_count / max(1, recent_message_count),
            recent_message_count=recent_message_count,
            seconds_since_bot_message=seconds_since_bot,
            pending_count=len(messages),
        )

    def _summarize_recent_history(self, now: float) -> Tuple[int, int, float]:
        """返回近期麦麦发言数、近期历史消息数，以及距麦麦上一次发言的秒数。"""

        history = self._runtime._recent_activity
        while history and history[0][0] < now - RECENT_PRESENCE_WINDOW_SECONDS:
            history.popleft()
        last_bot_at = self._runtime._last_bot_at
        seconds_since_bot = DEFAULT_SECONDS_SINCE_BOT_MESSAGE if last_bot_at is None else max(0.0, now - last_bot_at)
        return sum(is_bot for _, is_bot in history), len(history), seconds_since_bot
