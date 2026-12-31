"""AstrBot 侧核心适配：entry 构建、交接、图片、快速反应、设置与页面接口。

这里对应上游由 `src/` 其余模块承担、而 `maisaka/` 不能自带的那部分职责：
宿主事件与消息的接入、回复交回主流程、工具注册表的转发、配置页后端。上游
`src/maisaka/` 的同名模块只依赖 `src/config` 与 `src/common`，因此本包的
`config/`、`common/`、`utils/` 三个子包负责把宿主能力伪装成那两层的形态。
"""

from .astrbot_tools import available_tools, execute, specs_of
from .commands import is_command_message
from .entries import is_skipped_message, prepare_entry
from .handover import Handover
from .page_api import PageApi
from .settings import PluginSettings

__all__ = [
    "Handover",
    "PageApi",
    "PluginSettings",
    "available_tools",
    "execute",
    "is_command_message",
    "is_skipped_message",
    "prepare_entry",
    "specs_of",
]