"""记忆作用域。

决定一次读写涉及哪些 `chat_id`：

- 默认只读写当前会话
- `shared_memory_enabled` 打开时，查询扩展到所有会话（写入仍记原会话）
- `shared_memory_groups` 把若干会话绑成一组，查询时互相可见
- `filter_*` 决定整个会话是否允许读写

这三件事彼此独立：过滤控制「能不能用」，共享组控制「能看见谁」，全局共享
控制「是否看全部」。A_Memorix 里同样的语义由 `filter`、`shared_memory_groups`
与 `global_memory_sharing_enabled` 分别承担。
"""


from typing import Set

from ....services import sharing_group_service


# 管理页、来源统计与会话选择共用同一份段落归属；无会话的全局资料保留空归属。
PARAGRAPH_SCOPE_CTE = """
    WITH owners AS (
        SELECT p.hash, CAST(owner.value AS TEXT) AS chat_id
        FROM paragraphs p, json_tree(json_extract(p.metadata, '$.chat_id', '$.chat_ids',
            '$.session_id', '$.session_ids', '$.stream_id', '$.stream_ids')) owner
        WHERE owner.type IN ('text','integer') AND owner.value!=''
        UNION
        SELECT paragraph_hash, json_extract(metadata_json,'$.chat_id')
        FROM external_memory_refs WHERE json_extract(metadata_json,'$.chat_id')!=''
        UNION
        SELECT hash, substr(source,14) FROM paragraphs WHERE source LIKE 'chat_summary:%'
    ), paragraph_owners AS (
        SELECT hash, chat_id, COUNT(*) OVER (PARTITION BY hash) AS owner_count FROM owners
    ), scoped_paragraphs AS (
        SELECT p.hash, COALESCE(o.chat_id,'') AS chat_id, p.content, p.access_count,
               p.created_at, p.updated_at, p.deleted_at, p.is_deleted,
               CASE WHEN (b.value IS NOT NULL OR o.owner_count>1) AND instr(p.source,':')>0
                    THEN COALESCE(json_extract(b.value,'$.source_type'), substr(p.source,1,instr(p.source,':')-1))
                         || ':' || o.chat_id
                    ELSE p.source END AS source,
               CASE WHEN o.owner_count>1 OR b.value IS NOT NULL THEN COALESCE(b.value,'{}') END AS binding
        FROM paragraphs p LEFT JOIN paragraph_owners o ON p.hash=o.hash
        LEFT JOIN json_each(p.metadata, '$.dedup_chat_bindings') b ON b.key=o.chat_id
    ), scoped_relations AS (
        SELECT r.*, p.chat_id, p.hash AS evidence_hash, p.content AS evidence
        FROM relations r JOIN paragraph_relations pr ON pr.relation_hash=r.hash
        JOIN scoped_paragraphs p ON pr.paragraph_hash=p.hash AND p.is_deleted=0
        WHERE p.binding IS NULL OR r.hash IN (SELECT value FROM json_each(p.binding,'$.dedup_relation_hashes'))
    )
"""


class MemoryScope:
    """会话过滤与共享范围解析。"""

    def __init__(self, config: dict):
        # config 是扁平化的「memory_* -> 值」字典
        self.config = config
        self.session_ids: Set[str] = set()

    # ========== 过滤 ==========

    def _filter_chats(self) -> list[str]:
        raw = str(self.config.get("memory_filter_chats", "") or "")
        return [line.strip() for line in raw.splitlines() if line.strip()]

    def allowed(self, chat_id: str, user_id: str = "") -> bool:
        """当前会话是否允许读写记忆。

        名单为空时：黑名单全允许，白名单全拒绝——与 A_Memorix 一致，
        避免「白名单没配就等于全放开」这种意外。
        """
        if not self.config.get("memory_filter_enabled", False):
            return True
        chats = self._filter_chats()
        mode = str(self.config.get("memory_filter_mode", "blacklist") or "blacklist")
        matched = self._matches(chats, chat_id, user_id)
        if mode == "whitelist":
            return matched
        return not matched

    @staticmethod
    def _matches(entries: list[str], chat_id: str, user_id: str) -> bool:
        """`group:` / `user:` / `private:` 前缀匹配，裸字符串匹配任一项。"""
        for entry in entries:
            token = entry.strip()
            if not token:
                continue
            if token == chat_id:
                return True
            if token.startswith("group:"):
                if token.split(":", 1)[1] and token.split(":", 1)[1] in chat_id:
                    return True
            elif token.startswith(("user:", "private:")):
                target = token.split(":", 1)[1]
                if target and user_id and target == user_id:
                    return True
            elif token in chat_id or (user_id and token == user_id):
                return True
        return False

    # ========== 共享范围 ==========

    def search_chat_ids(self, chat_id: str) -> list[str] | None:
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
