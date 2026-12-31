"""场景选择边界：业务场景必须有明确类型，未绑定请求只使用通用提示词。"""

from typing import TYPE_CHECKING, Optional

from .base import ChatScene
from .group.behavior import GroupChatScene
from .private.behavior import PrivateChatScene
from .prompting import ChatPromptProfile, UnscopedPromptProfile

if TYPE_CHECKING:
    from ..runtime import ChatRuntime
    from ..turn_trigger.scheduler import MessageTurnScheduler

_GROUP = GroupChatScene()
_PRIVATE = PrivateChatScene()
_UNSCOPED_PROMPTS = UnscopedPromptProfile()


def get_scene(is_group: bool) -> ChatScene:
    if is_group is True:
        return _GROUP
    if is_group is False:
        return _PRIVATE
    raise ValueError("聊天场景必须明确为群聊或私聊")


def is_group_session_id(session_id: str) -> bool:
    """AstrBot 只有 FriendMessage 是私聊，OtherMessage 与群聊使用相同场景。"""
    parts = session_id.split(":", 2)
    return len(parts) < 2 or parts[1].strip().lower() != "friendmessage"


def get_session_scene(session_id: str) -> ChatScene:
    return get_scene(is_group_session_id(session_id))


def get_prompt_profile(is_group: Optional[bool]) -> ChatPromptProfile:
    return _UNSCOPED_PROMPTS if is_group is None else get_scene(is_group).prompts


def create_turn_scheduler(runtime: "ChatRuntime") -> "MessageTurnScheduler":
    return runtime.scene.create_scheduler(runtime)
