"""按管理员的一次性请求移除按会话分裂的旧画像，保留会话记忆。"""

from contextlib import ExitStack
from pathlib import Path
from typing import Dict

from ..A_memorix.core.runtime.runtime_writer_lock import RuntimeWriterLock
from ..A_memorix.core.storage.metadata_store import MetadataStore
from ..common.logger import get_logger


logger = get_logger("person_info")


def reset_session_profiles(data_dir: Path) -> Dict[str, int]:
    """在内核启动前或离线执行。只处理第一项为完整消息来源的旧人物键。"""
    request = data_dir / ".reset-session-profiles"
    if not request.is_file():
        return {}
    people = data_dir.parent / "MaiBot.db"
    if not people.is_file() or not (data_dir / "metadata" / "metadata.db").is_file():
        raise FileNotFoundError("重置旧画像需要已有的 MaiBot.db 和 metadata.db")
    counts: Dict[str, int] = {}
    with ExitStack() as stack:
        lock = RuntimeWriterLock(data_dir / ".a_memorix_runtime_writer.lock")
        lock.acquire()
        stack.callback(lock.release)
        store = MetadataStore(data_dir / "metadata")
        stack.callback(store.close)
        store.connect()
        with store.transaction(immediate=True) as db:
            db.execute("ATTACH DATABASE ? AS people", (str(people),))
            db.execute("""
                CREATE TEMP TABLE old_profiles AS
                SELECT person_id FROM person_identities WHERE platform LIKE '%:%:%'
                UNION SELECT person_id FROM people.person_info WHERE platform LIKE '%:%:%'
                UNION SELECT person_id FROM person_profile_snapshots
                    WHERE json_valid(person_id) AND json_extract(person_id,'$[0]') LIKE '%:%:%'
            """)
            db.execute("""
                CREATE TEMP TABLE old_claims AS SELECT claim_id FROM fact_claims
                WHERE scope_type='person' AND scope_id IN (SELECT person_id FROM old_profiles)
            """)
            db.execute("""
                DELETE FROM fact_transitions WHERE old_claim_id IN (SELECT claim_id FROM old_claims)
                    OR new_claim_id IN (SELECT claim_id FROM old_claims)
            """)
            db.execute("DELETE FROM fact_evidence WHERE claim_id IN (SELECT claim_id FROM old_claims)")
            counts["fact_claims"] = db.execute(
                "DELETE FROM fact_claims WHERE claim_id IN (SELECT claim_id FROM old_claims)"
            ).rowcount
            # 共享段落仍属于原会话；只下线没有其他来源的独立人物事实。
            hashes = [row[0] for row in db.execute("""
                SELECT hash FROM paragraphs p WHERE source IN (SELECT 'person_fact:' || person_id FROM old_profiles)
                  AND NOT EXISTS (SELECT 1 FROM external_memory_refs r
                      WHERE r.paragraph_hash=p.hash AND r.source_type!='person_fact')
                  AND NOT EXISTS (SELECT 1 FROM fact_evidence e WHERE e.evidence_id=p.hash)
            """)]
            counts["paragraphs"] = store.mark_as_deleted(hashes, "paragraph", reason="reset_session_profiles")
            db.execute("""
                DELETE FROM external_memory_refs WHERE source_type='person_fact'
                  AND json_extract(metadata_json,'$.person_id') IN (SELECT person_id FROM old_profiles)
            """)
            for table in (
                "person_profile_refresh_queue", "person_profile_active_persons", "person_profile_snapshots",
                "person_profile_overrides", "person_profile_alias_overrides", "person_identity_aliases",
                "person_identities", "people.person_info",
            ):
                counts[table] = db.execute(
                    f"DELETE FROM {table} WHERE person_id IN (SELECT person_id FROM old_profiles)"
                ).rowcount
        request.unlink()
    logger.info(f"旧会话画像已清理：{counts}")
    return counts
