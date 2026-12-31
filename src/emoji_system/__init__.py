"""表情包系统。

对应上游 `src/emoji_system/`：`emoji_manager.py` 的 `EmojiManager` 负责收集、打标与登记，
`semantic_match.py` 建立向量索引并匹配 Planner 显式指定的表情，
`emoji_cache_cleanup.py` 清理未注册的缓存文件与记录。
"""

from .emoji_cache_cleanup import run_emoji_cache_cleanup
from .emoji_manager import EmojiManager
from .semantic_match import match_emoji_description

__all__ = ["EmojiManager", "match_emoji_description", "run_emoji_cache_cleanup"]
