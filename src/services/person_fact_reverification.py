"""将旧自动提取的人物事实按当前准入规则恢复为稳定事实。"""

from typing import Any, Dict
import json

from ..common.async_work import run_sync_work
from ..common.logger import get_logger
from ..person_info.person_info import get_person_id
from .memory_service import MemoryService


logger = get_logger("person_fact_reverification")


async def reclassify_historical_person_facts(
    memory_service: MemoryService, cursor: str = "", limit: int = 50,
) -> Dict[str, Any]:
    """仅处理有同会话、同一人物和消息来源的历史自动提取记录。"""
    async with memory_service.use_kernel() as kernel:
        rows = await run_sync_work(
            kernel.metadata_store.query,
            """
            SELECT c.claim_id, c.scope_id AS person_id, c.value_text,
                   p.metadata AS paragraph_metadata, p.content AS source_text
            FROM fact_claims c
            JOIN fact_evidence e ON e.claim_id = c.claim_id
              AND e.evidence_type = 'paragraph' AND e.stance = 'support'
            JOIN paragraphs p ON p.hash = e.evidence_id
            WHERE c.scope_type = 'person' AND c.status = 'active'
              AND c.authority = 'summary_derived' AND c.stability = 'uncertain'
              AND c.profile_section = 'uncertain_notes' AND c.claim_id > ?
              AND (p.is_deleted IS NULL OR p.is_deleted = 0)
              AND e.evidence_id = (
                  SELECT MIN(e2.evidence_id) FROM fact_evidence e2
                  JOIN paragraphs p2 ON p2.hash = e2.evidence_id
                  WHERE e2.claim_id = c.claim_id AND e2.evidence_type = 'paragraph'
                    AND e2.stance = 'support'
                    AND (p2.is_deleted IS NULL OR p2.is_deleted = 0)
                    AND json_valid(p2.metadata)
                    AND json_extract(p2.metadata, '$.evidence_source') = 'user_supported'
              )
            ORDER BY c.claim_id ASC LIMIT ?
            """,
            (cursor, max(1, limit) + 1),
        )
    has_more = len(rows) > limit
    rows = rows[:limit]
    promoted = 0
    for row in rows:
        try:
            metadata = json.loads(str(row["paragraph_metadata"] or "{}"))
        except (TypeError, ValueError):
            logger.warning(f"历史人物事实证据元数据无效: claim_id={row['claim_id']}")
            continue
        if not isinstance(metadata, dict):
            continue
        if metadata.get("evidence_source") != "user_supported":
            continue
        if metadata.get("person_id") != row["person_id"] or not metadata.get("evidence_message_ids"):
            continue
        if row["source_text"].strip() != row["value_text"].strip():
            continue
        try:
            identity = json.loads(row["person_id"])
        except ValueError:
            continue
        if not isinstance(identity, list) or len(identity) != 2 or not all(isinstance(v, str) and v for v in identity):
            continue
        chat = metadata.get("chat_id")
        user = identity[1]
        # 旧版自动写入记录使用 platform 存放完整会话 ID。
        evidence_session = metadata.get("session_id", metadata.get("platform"))
        if not chat or evidence_session != chat or get_person_id(chat, user) != row["person_id"]:
            continue
        if not memory_service.plugin.memory_scope.allowed(chat, user):
            continue
        current = await memory_service.fact_admin(action="get", claim_id=str(row["claim_id"]))
        claim = current.get("claim") if isinstance(current, dict) else None
        if not isinstance(claim, dict) or (
            claim.get("authority"), claim.get("status"), claim.get("stability"), claim.get("profile_section"),
            claim.get("scope_id"), claim.get("value_text"),
        ) != ("summary_derived", "active", "uncertain", "uncertain_notes", row["person_id"], row["value_text"]):
            continue
        result = await memory_service.fact_admin(
            action="update",
            claim_id=str(row["claim_id"]),
            authority="direct_user",
            stability="stable",
            profile_section="stable_facts",
            confidence=1.0,
            reason="historical_person_fact_reclassified",
        )
        if not result.get("success"):
            raise RuntimeError(f"历史人物事实晋升失败: {row['claim_id']}: {result.get('error')}")
        promoted += 1
    return {
        "processed": len(rows),
        "promoted": promoted,
        "next_cursor": str(rows[-1]["claim_id"]) if rows else cursor,
        "has_more": has_more,
    }
