"""聊天场景的行为边界；共享引擎只依赖此接口。"""

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, List, Literal, Optional, Sequence, Tuple

from .prompting import ChatPromptProfile

if TYPE_CHECKING:
    from ...chat.message_receive.message import SessionMessage
    from ..runtime import ChatRuntime
    from ..memory.person_profile import PersonProfileCandidate
    from ..quote.counter import ReplyQuoteContext
    from ..turn_trigger.scheduler import MessageTurnScheduler

DebounceMode = Literal["off", "fast", "natural", "steady"]
QuoteFrequency = Literal["never", "occasionally", "often"]


def normalize_quote_frequency(mode: str) -> QuoteFrequency:
    """引用频率档位；非法值退回 `occasionally`。

    引用频率只是概率参数，写错不该让整条回复失败。
    """
    return mode if mode in ("never", "occasionally", "often") else "occasionally"


class ChatScene(ABC):
    is_group: bool
    silent_reason: str
    prompts: ChatPromptProfile

    @abstractmethod
    def create_scheduler(self, runtime: "ChatRuntime") -> "MessageTurnScheduler": ...

    @property
    @abstractmethod
    def max_context_size(self) -> int: ...

    @property
    @abstractmethod
    def debounce_mode(self) -> DebounceMode: ...

    @property
    @abstractmethod
    def quote_frequency(self) -> QuoteFrequency: ...

    @property
    @abstractmethod
    def allow_reply_at(self) -> bool: ...

    @abstractmethod
    def base_reply_frequency(self, session_id: str) -> float: ...

    @abstractmethod
    def effective_reply_frequency(self, runtime: "ChatRuntime") -> float: ...

    @abstractmethod
    def update_message_trigger(self, runtime: "ChatRuntime", message: "SessionMessage") -> None: ...

    @abstractmethod
    def finish_debounce(self, runtime: "ChatRuntime", message: "SessionMessage", reason: str) -> str: ...

    @abstractmethod
    def allows_memory_from(self, source_is_group: bool) -> bool: ...

    @abstractmethod
    def quote_probability(
        self, context: "ReplyQuoteContext", bot_user_id: str, text: str, frequency: QuoteFrequency
    ) -> float: ...

    @abstractmethod
    def collect_person_profiles(
        self,
        anchor_message: "SessionMessage",
        pending_messages: Optional[Sequence["SessionMessage"]],
        *,
        max_profiles: int,
    ) -> List["PersonProfileCandidate"]: ...

    @abstractmethod
    def detect_mentions(self, message: "SessionMessage") -> Tuple[bool, bool, float]: ...
