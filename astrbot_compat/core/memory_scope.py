"""记忆作用域。

决定一次读写涉及哪些 `chat_id`：

- 默认只读写当前会话
- `memory_shared_enabled` 打开时，查询扩展到所有会话（写入仍记原会话）
- `memory_shared_groups` 把若干会话绑成一组，查询时互相可见
- `memory_filter_*` 决定会话或发送者是否允许读写

这三件事彼此独立：过滤控制「能不能用」，共享组控制「能看见谁」，全局共享
控制「是否看全部」。A_Memorix 里同样的语义由 `filter`、`shared_memory_groups`
与 `global_memory_sharing_enabled` 分别承担。
"""

from typing import List, Optional, Set

from ...src.services import sharing_group_service


class MemoryScope:
    """会话过滤与共享范围解析。"""

    def __init__(self, config: dict):
        # config 是扁平化的「memory_* -> 值」字典
        self.config = config
        self.session_ids: Set[str] = set()

    # ========== 过滤 ==========

    def allowed(self, chat_id: str, user_id: str = "") -> bool:
        """当前会话是否允许读写记忆。

        名单为空时：黑名单全允许，白名单全拒绝——与 A_Memorix 一致，
        避免「白名单没配就等于全放开」这种意外。
        """
        if not self.config.get("memory_filter_enabled", False):
            return True
        entries = {line.strip() for line in self.config["memory_filter_chats"].splitlines() if line.strip()}
        # group: 只匹配群目标，不把短群号当成完整 UMO 的子串。
        targets = {chat_id}
        if user_id:
            targets.update((user_id, f"user:{user_id}", f"private:{user_id}"))
        platform, _, target = chat_id.partition(":")
        kind, _, target_id = target.partition(":")
        if platform and target_id:
            targets.add(target_id)
            if kind == "GroupMessage":
                targets.add(f"group:{target_id}")
        matched = not entries.isdisjoint(targets)
        if self.config["memory_filter_mode"] == "whitelist":
            return matched
        return not matched

    # ========== 共享范围 ==========

    def search_chat_ids(self, chat_id: str) -> Optional[List[str]]:
        """一次检索应覆盖的会话列表，`None` 表示不限会话。

        图片记忆的检索要的是「范围」而不是「枚举出的会话 ID 列表」：那些表按
        `chat_id` 列过滤，全局共享时给空列表会被理解成「一条也不看」，给
        `None` 才是「全看」。与上游 `host_service.py` 的 `image_memory` 分支
        同口径——`resolve_scope()` 判为全局共享时传 `None`。

        内核文本检索也使用这份共享范围。
        """
        if chat_id:
            self.session_ids.add(chat_id)
        scope, global_scope = sharing_group_service.resolve_scope(chat_id, "memory", self.session_ids)
        return None if global_scope else sorted(scope) or [chat_id]
