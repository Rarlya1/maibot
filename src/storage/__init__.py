"""插件自有功能库。

`features.db` 存放词频、表达、黑话和表情包数据；建库不修改已有表结构。
长期记忆使用 `src/A_memorix` 下的独立内核与数据库。
"""

from .store import MemoryStore

__all__ = ["MemoryStore"]
