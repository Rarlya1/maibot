"""模型工具。

把 A_Memorix 的 Tool 接口暴露给 AstrBot 的模型层，让模型能主动检索与写入
记忆，而不只是被动接受注入。

只注册四个高频工具，不追求覆盖 A_Memorix 的全部管理面：

- `search_memory`       检索长期记忆
- `ingest_text`         写入一条文本记忆
- `get_person_profile`  读取人物画像
- `memory_stats`        查看记忆规模

管理类工具（图谱增删、导入、调优、回收站）刻意不做成模型工具：它们需要
明确的运维意图，交给记忆控制台页面更安全，避免模型误删记忆。
"""

import json

from ....common.logger import get_logger
from .....astrbot_compat.event import AstrMessageEvent
from ....config.config import global_config
from ....services.memory_service import MEMORY_RESULT_MAX_CHARS

logger = get_logger("maisaka_memory_tools")

_SEARCH_SCHEMA = {
    "type": "object",
    "properties": {
        "query": {"type": "string", "description": "检索关键词或自然语言问题"},
        "limit": {
            "type": "integer",
            "description": "返回条数，可省略，省略时取插件设置的默认条数",
        },
    },
    "required": ["query"],
}

_INGEST_SCHEMA = {
    "type": "object",
    "properties": {
        "content": {"type": "string", "description": "要记住的文本内容"},
        "tags": {
            "type": "array",
            "items": {"type": "string"},
            "description": "可选标签",
        },
    },
    "required": ["content"],
}

_PROFILE_SCHEMA = {
    "type": "object",
    "properties": {
        "person_id": {"type": "string", "description": "要查询的用户 ID"},
    },
    "required": ["person_id"],
}

_STATS_SCHEMA = {"type": "object", "properties": {}}

class MemoryTools:
    """记忆工具的定义、注册与执行。"""

    def __init__(self, plugin):
        self.plugin = plugin
        self._registered = False

    # ========== 注册 ==========

    def refresh(self) -> None:
        """配置变更后重注册，让开关立即生效。"""
        if self._registered:
            self.unregister()
        self.register()

    def register(self) -> None:
        if self._registered:
            return
        if not global_config.a_memorix.plugin.enabled or not global_config.memory_tuning.agent_tools_enabled:
            return
        from .....astrbot_compat.core.tooling import FunctionTool

        tools = [
            FunctionTool(
                name="search_memory",
                description=(
                    "检索长期记忆。当用户提到过去发生过的事、此前约定、"
                    "或你需要在历史对话里找依据时调用。"
                ),
                parameters=_SEARCH_SCHEMA,
                handler=self.search_memory,
            ),
            FunctionTool(
                name="ingest_text",
                description=(
                    "把一段值得长期记住的信息写入记忆。仅在用户明确要求记住，"
                    "或出现稳定的偏好、约定、事实时调用。"
                ),
                parameters=_INGEST_SCHEMA,
                handler=self.ingest_text,
            ),
            FunctionTool(
                name="get_person_profile",
                description="读取某个用户的人物画像，了解其身份、风格与偏好。",
                parameters=_PROFILE_SCHEMA,
                handler=self.get_person_profile,
            ),
            FunctionTool(
                name="memory_stats",
                description="查看长期记忆的规模统计。",
                parameters=_STATS_SCHEMA,
                handler=self.memory_stats,
            ),
        ]
        try:
            self.plugin.context.add_llm_tools(*tools)
            self._registered = True
            logger.info("[A_Memorix] 已注册 4 个记忆工具")
        except Exception as e:
            logger.warning(f"[A_Memorix] 注册记忆工具失败: {e}")

    def unregister(self) -> None:
        """从模型层移除工具。工具注册表由核心持有，只能按名删除。"""
        if not self._registered:
            return
        try:
            registry = self.plugin.context.provider_manager.llm_tools
            for name in (
                "search_memory",
                "ingest_text",
                "get_person_profile",
                "memory_stats",
            ):
                registry.remove_func(name)
        except Exception as e:
            logger.debug(f"[A_Memorix] 移除记忆工具失败: {e}")
        self._registered = False

    # ========== 工具实现 ==========

    async def search_memory(self, event: AstrMessageEvent, query: str, limit=None):
        """检索长期记忆。

        `limit` 不给时取配置的默认条数，与 MaiBot `query_memory` 的
        `default_limit` 同一口径：参数优先，未给则回退配置，上下限仍夹在 1..20。
        """
        chat_id = event.unified_msg_origin
        if not self.plugin.memory_scope.allowed(chat_id, event.get_sender_id() or ""):
            return "当前会话未开启记忆。"
        default_limit = max(1, global_config.memory_tuning.query_default_limit)
        try:
            limit = int(limit or default_limit)
        except (TypeError, ValueError):
            limit = default_limit
        limit = max(1, min(20, limit))
        result = await self.plugin.memory_service.search(
            query, chat_id=chat_id, limit=limit, user_id=event.get_sender_id(), group_id=event.get_group_id(),
        )
        if not result.success:
            return f"检索失败：{result.error}"
        if result.filtered:
            return "当前请求被聊天过滤策略跳过，未执行长期记忆检索。"
        if not result.hits:
            return "没有找到相关记忆。"
        content = result.to_text(limit=limit, truncate_content=False, chat_id=chat_id)
        if len(content) <= MEMORY_RESULT_MAX_CHARS:
            return content
        per_hit = MEMORY_RESULT_MAX_CHARS // len(result.hits) - 16
        return result.to_text(limit=limit, max_content_chars=per_hit, chat_id=chat_id)

    async def ingest_text(self, event: AstrMessageEvent, content: str, tags=None):
        """写入一条文本记忆。"""
        chat_id = event.unified_msg_origin
        if not self.plugin.memory_scope.allowed(chat_id, event.get_sender_id() or ""):
            return "当前会话未开启记忆。"
        if not content.strip():
            return "内容为空，未写入。"
        result = await self.plugin.memory_service.ingest_text(
            chat_id=chat_id, text=content, source_type="tool", external_id="", tags=list(tags or [])
        )
        if not result.success:
            return f"写入失败：{result.detail}"
        if result.stored_ids:
            return f"已记住（hash={result.stored_ids[0]}）。"
        return f"未重复写入：{result.detail}"

    async def get_person_profile(self, event: AstrMessageEvent, person_id: str):
        """读取人物画像。"""
        chat_id = event.unified_msg_origin
        if not self.plugin.memory_scope.allowed(chat_id, event.get_sender_id() or ""):
            return "当前会话未开启记忆。"
        if not global_config.a_memorix.person_profile.enabled:
            return "人物画像已关闭。"
        profile = await self.plugin.memory_service.get_person_profile(person_id, chat_id=chat_id)
        if profile.error:
            return f"人物画像查询失败：{profile.error}"
        return profile.summary or "还没有这个人的画像。"

    async def memory_stats(self, event: AstrMessageEvent):
        """查看记忆规模。"""
        if not self.plugin.memory_scope.allowed(event.unified_msg_origin, event.get_sender_id() or ""):
            return "当前会话未开启记忆。"
        stats = await self.plugin.memory_service.memory_stats()
        return json.dumps(stats, ensure_ascii=False, indent=2)
