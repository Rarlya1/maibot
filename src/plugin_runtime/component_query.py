"""MaiBot 实例内的命令组件查询；不接管 AstrBot 已注册的处理器。"""

from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Dict, Literal, Optional, Pattern, Set, Tuple

CommandExecutor = Callable[..., Awaitable[Tuple[bool, Optional[str], int]]]


@dataclass(slots=True)
class CommandInfo:
    plugin_name: str
    name: str
    compiled_pattern: Optional[Pattern[str]]
    executor: CommandExecutor
    permission: Literal["operator", "everyone"] = "operator"
    enabled: bool = True
    disabled_sessions: Set[str] = field(default_factory=set)
    plugin_config: Dict[str, Any] = field(default_factory=dict)
    aliases: Tuple[str, ...] = ()


CommandMatch = Tuple[CommandExecutor, Dict[str, Any], CommandInfo]


class ComponentQueryService:
    """从当前实例已注册的组件中解析命令，同一条消息仅匹配一次。"""

    def __init__(self) -> None:
        self.commands: Dict[str, CommandInfo] = {}

    def find_command_by_text(self, text: str, session_id: Optional[str] = None) -> Optional[CommandMatch]:
        """根据文本查找匹配的命令。

        Args:
            text: 待匹配的文本内容。
            session_id: 提供会话 ID 时排除该会话禁用的命令。

        Returns:
            Optional[CommandMatch]: 执行器、命名捕获组与命令信息。别名匹配时捕获组为空。
        """

        for command in self.commands.values():
            if not command.enabled or session_id in command.disabled_sessions:
                continue
            if command.compiled_pattern:
                if match := command.compiled_pattern.search(text):
                    return command.executor, match.groupdict(), command
            for alias in command.aliases:
                if text.startswith(alias):
                    return command.executor, {}, command
        return None
