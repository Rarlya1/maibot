"""MaiBot 实例内的命令组件查询；不接管 AstrBot 已注册的处理器。"""

from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Dict, Literal, Optional, Pattern, Set, Tuple

CommandExecutor = Callable[..., Awaitable[Tuple[bool, Optional[str], int]]]


@dataclass(slots=True)
class CommandInfo:
    plugin_name: str
    name: str
    compiled_pattern: Pattern[str]
    executor: CommandExecutor
    permission: Literal["operator", "everyone"] = "operator"
    enabled: bool = True
    disabled_sessions: Set[str] = field(default_factory=set)
    plugin_config: Dict[str, Any] = field(default_factory=dict)


CommandMatch = Tuple[CommandExecutor, Dict[str, Any], CommandInfo]


class ComponentQueryService:
    """从当前实例已注册的组件中解析命令，同一条消息仅匹配一次。"""

    def __init__(self) -> None:
        self.commands: Dict[str, CommandInfo] = {}

    def find_command_by_text(self, text: str, session_id: str) -> Optional[CommandMatch]:
        """通过命令正则匹配文本，返回执行器、命名捕获组与命令信息。"""
        for command in self.commands.values():
            if not command.enabled or session_id in command.disabled_sessions:
                continue
            if match := command.compiled_pattern.search(text):
                return command.executor, match.groupdict(), command
        return None
