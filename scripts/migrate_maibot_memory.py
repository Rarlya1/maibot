"""将 AstrBot 版 MaiBot 的旧 memory.db 离线转入 v31；不在插件启动时扫描或升级旧库。"""

from collections import Counter, defaultdict
from contextlib import ExitStack, closing
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Dict, List, Optional
import argparse
import json
import sqlite3
import time

from maibot.src.A_memorix.core.image.asset_store import ImageAssetStore
from maibot.src.A_memorix.core.runtime.runtime_writer_lock import RuntimeWriterLock
from maibot.src.A_memorix.core.storage.metadata_store import MetadataStore
from maibot.src.A_memorix.core.utils.hash import compute_entity_hash, compute_paragraph_hash
from maibot.src.A_memorix.core.utils.memory_scope import PARAGRAPH_SCOPE_CTE
from maibot.src.A_memorix.core.utils.runtime_payloads import build_source, resolve_knowledge_type
from maibot.src.A_memorix.core.utils.summary_identity import observe_identity


IMAGE_TABLES = (
    "image_assets", "image_occurrences", "image_observations", "image_pending_descriptions",
    "image_description_compensations", "image_memory_links",
)


def migrate(data_dir: Path, target: Path, image_cache: Optional[Path] = None) -> Dict[str, int]:
    """只接收原版插件格式；已有目标段落、图谱或图片时拒绝覆盖。"""
    uri = (data_dir / "memory.db").resolve().as_uri() + "?mode=ro"
    counts = Counter()
    with ExitStack() as stack:
        old = stack.enter_context(closing(sqlite3.connect(uri, uri=True)))
        old.row_factory = sqlite3.Row
        old.execute("PRAGMA query_only=ON")
        old.execute("BEGIN")
        if old.execute("PRAGMA quick_check").fetchone()[0] != "ok":
            raise ValueError("旧库完整性检查失败")
        paragraphs = old.execute("SELECT * FROM paragraphs WHERE is_deleted=0 ORDER BY created_at,hash").fetchall()
        if not paragraphs:
            raise ValueError("旧库没有可导入段落")
        lock = RuntimeWriterLock(target / ".a_memorix_runtime_writer.lock")
        lock.acquire()
        stack.callback(lock.release)
        store = MetadataStore(target / "metadata")
        stack.callback(store.close)
        store.connect()
        assets = ImageAssetStore(target / "images" / "assets", max_bytes=20 * 1024 * 1024, max_pixels=40_000_000)
        images = {row["content_hash"]: dict(row) for row in old.execute("SELECT * FROM image_assets")}
        remaining = set(images)
        roots = [data_dir / "images" / "assets", data_dir / "emojis"]
        if image_cache is not None:
            roots.append(image_cache)
        files: Dict[str, Path] = {}
        for root in roots:
            sizes = {images[key]["byte_size"] for key in remaining}
            for path in root.rglob("*"):
                if not remaining:
                    break
                if path.is_symlink() or not path.is_file() or path.stat().st_size not in sizes:
                    continue
                digest = assets.content_hash(path.read_bytes())
                if digest in remaining:
                    files[digest] = path
                    remaining.remove(digest)
        counts["missing_files"] = len(remaining)
        for digest in remaining:
            images[digest]["status"] = "missing"

        published = stack.enter_context(ExitStack())
        with store.transaction(immediate=True) as db:
            for table in ("paragraphs", "entities", "relations", "episodes", "external_memory_refs",
                          "chat_summary_checkpoints", "episode_rebuild_sources", *IMAGE_TABLES):
                if db.execute(f"SELECT 1 FROM {table} LIMIT 1").fetchone():
                    raise ValueError(f"目标 {table} 非空，停止导入")
            if old.execute("SELECT 1 FROM person_profile_aliases LIMIT 1").fetchone():
                raise ValueError("旧库含未限定会话的手工别名，需先核对归属")
            if old.execute("SELECT 1 FROM image_memory_links LIMIT 1").fetchone():
                raise ValueError("旧图文关联需先转换目标标识")
            # 旧实体没有段落外键。只取本会话里的字面提及与三元组两端，不能据此认领人物身份。
            names = defaultdict(dict)
            for row in old.execute("SELECT * FROM entities WHERE is_deleted=0 ORDER BY created_at"):
                name = row["name"]
                key = store.add_entity(name)
                names[row["chat_id"]][name.lower()] = key
                db.execute("UPDATE entities SET created_at=MIN(created_at,?), appearance_count=appearance_count+? "
                           "WHERE hash=?", (row["created_at"], row["appearance_count"] - 1, key))
                counts["entity_sources"] += 1
            relations: Dict[str, List[sqlite3.Row]] = defaultdict(list)
            for row in old.execute("SELECT * FROM relations"):
                relations[row["source_paragraph"]].append(row)
            relation_keys = set()
            pkeys = {}
            unique_keys = set()
            summaries = {}
            for row in paragraphs:
                chat, kind, text = row["chat_id"], row["source_type"], row["content"]
                if not chat or kind not in ("chat", "chat_summary"):
                    raise ValueError("段落缺少会话或来源类型不支持")
                key = compute_paragraph_hash(text)
                external_id = "legacy:memory.db:" + row["hash"]
                source = build_source(kind, chat, [])
                lowered = text.lower()
                entity_keys = {value for name, value in names[chat].items() if name in lowered}
                edges = relations.pop(row["hash"], [])
                edge_keys = []
                for edge in edges:
                    if edge["chat_id"] != chat:
                        raise ValueError("关系与来源段落会话不一致")
                    entity_keys.update(compute_entity_hash(edge[field]) for field in ("subject", "object"))
                    edge_keys.append(store.compute_relation_hash(edge["subject"], edge["predicate"], edge["object"]))
                metadata = {
                    **json.loads(row["metadata"]), "chat_id": chat, "source_type": kind, "external_id": external_id,
                    "dedup_entity_hashes": sorted(entity_keys), "dedup_relation_hashes": edge_keys,
                }
                store.add_paragraph(text, source=source, metadata=metadata, knowledge_type=resolve_knowledge_type(kind),
                                    time_meta=dict(row))
                if key not in unique_keys:
                    unique_keys.add(key)
                    db.execute("""UPDATE paragraphs SET created_at=:created_at, updated_at=:updated_at,
                               word_count=:word_count, is_permanent=:is_permanent, last_accessed=:last_accessed,
                               access_count=:access_count, expires_at=:expires_at WHERE hash=:key""", {**row, "key": key})
                    store.enqueue_paragraph_vector_backfill(key, created_at=row["created_at"])
                pkeys[row["hash"]] = key
                store.upsert_external_memory_ref(external_id=external_id, paragraph_hash=key, source_type=kind,
                                                 metadata={"chat_id": chat, "legacy_source": row["source"]})
                db.execute("UPDATE external_memory_refs SET created_at=? WHERE external_id=?",
                           (row["created_at"], external_id))
                if kind == "chat_summary":
                    summaries[chat, text] = external_id
                for entity in entity_keys:
                    store.link_paragraph_entity(key, entity)
                for edge in edges:
                    edge_key = store.add_relation(edge["subject"], edge["predicate"], edge["object"],
                                                  confidence=edge["confidence"], source_paragraph=key)
                    if edge_key not in relation_keys:
                        db.execute("""UPDATE relations SET created_at=:created_at, last_accessed=:last_accessed,
                            access_count=:access_count, last_access_reinforced_at=:last_access_reinforced_at,
                            is_permanent=:is_permanent, is_inactive=:is_inactive, inactive_since=:inactive_since,
                            inactive_reason=:inactive_reason, is_pinned=:is_pinned, protected_until=:protected_until,
                            last_reinforced=:last_reinforced, retention_strength=:retention_strength,
                            retention_anchor_at=:retention_anchor_at, next_lifecycle_at=:next_lifecycle_at,
                            reinforcement_count=:reinforcement_count WHERE hash=:key""", {**edge, "key": edge_key})
                        relation_keys.add(edge_key)
            if relations:
                raise ValueError("关系引用了缺失或已删除的段落")
            store.reenqueue_authoritative_relation_graph_projection_jobs([{"relation_hash": key} for key in relation_keys])

            # 旧窗口按时间正序截断，time_end 可能晚于实际采用的最后一条，以 message_count 为准。
            triggers = Counter()
            for row in old.execute("SELECT * FROM episodes WHERE is_deleted=0 ORDER BY created_at"):
                chat = row["chat_id"]
                members = old.execute("""SELECT hash FROM paragraphs WHERE is_deleted=0 AND source_type='chat'
                    AND chat_id=? AND created_at BETWEEN ? AND ? ORDER BY created_at LIMIT ?""",
                    (chat, row["time_start"], row["time_end"], row["message_count"]))
                keys = [pkeys[item[0]] for item in members]
                if len(set(keys)) != row["message_count"] or row["source"] != f"chat_summary:{chat}":
                    raise ValueError("旧 Episode 的来源或窗口条数不匹配")
                summary = f"[{row['title']}] {row['content']}"
                if (chat, summary) not in summaries:
                    summary = row["content"]
                external_id = summaries.pop((chat, summary))
                store.upsert_episode({
                    "episode_id": row["hash"], "source": row["source"], "title": row["title"], "summary": row["content"],
                    "event_time_start": row["time_start"], "event_time_end": row["time_end"], "evidence_ids": keys,
                    "paragraph_count": len(keys), "created_at": row["created_at"], "updated_at": row["created_at"],
                    "segmentation_model": "legacy:memory.db",
                })
                store.bind_episode_paragraphs(row["hash"], keys)
                triggers[chat] += len(keys)
                store.record_summary_checkpoint(external_id=external_id, chat_id=chat, trigger_message_count=triggers[chat])
                db.execute("UPDATE chat_summary_checkpoints SET created_at=? WHERE external_id=?",
                           (row["created_at"], external_id))
            if summaries:
                raise ValueError("旧摘要存在未关联的 Episode")
            # add_paragraph 触发的来源重建不能覆盖刚按原有窗口写入的情节。入口已检查队列为空。
            db.execute("DELETE FROM episode_rebuild_sources WHERE source IN (SELECT source FROM paragraphs)")

            for row in old.execute("SELECT * FROM person_profiles ORDER BY created_at"):
                identity = observe_identity(store, platform=row["chat_id"], user_id=row["person_id"], aliases=[row["name"]])
                pid = identity["person_id"]
                latest = store.get_latest_person_profile_snapshot(pid)
                if latest and (latest["evidence_ids"] or latest["fact_claim_ids"] or latest["vector_evidence"]
                               or latest["relation_edges"]):
                    raise ValueError("目标已有带证据的画像，需先核对版本")
                text = row["auto_content"] if row["is_override"] else row["content"]
                if text:
                    store.upsert_person_profile_snapshot(pid, text, aliases=[row["name"]], updated_at=row["updated_at"],
                                                         expires_at=time.time() + 6 * 3600, source_note="legacy:memory.db")
                if row["is_override"]:
                    if store.get_person_profile_override(pid):
                        raise ValueError("目标已有手工覆盖，需先核对内容")
                    store.set_person_profile_override(pid, row["content"], source="legacy:memory.db", updated_at=row["updated_at"])
                counts["profiles"] += 1

            for table in IMAGE_TABLES:
                records = list(images.values()) if table == "image_assets" else old.execute(f"SELECT * FROM {table}").fetchall()
                if records:
                    columns = list(records[0].keys())
                    if columns != [info[1] for info in db.execute(f"PRAGMA table_info({table})")]:
                        raise ValueError(f"{table} 字段与当前版本不一致")
                    db.executemany(f"INSERT INTO {table} VALUES ({','.join('?' for _ in columns)})",
                                   ([row[col] for col in columns] for row in records))
                    counts[table] = len(records)
            if not (store.ensure_paragraph_tokenized_fts_schema(db) and store.ensure_paragraph_tokenized_fts_backfilled(db)
                    and store.ensure_paragraph_ngram_schema(db) and store.ensure_paragraph_ngram_backfilled(conn=db)):
                raise RuntimeError("段落稀疏索引构建失败")
            for table in ("paragraphs", "entities", "relations", "episode_paragraphs", "episodes", "chat_summary_checkpoints",
                          "paragraph_vector_backfill", "relation_graph_projection_jobs", "paragraphs_tokenized_fts"):
                counts[table] = db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            if not db.in_transaction:
                raise RuntimeError("迁移事务已中断")
            scoped = db.execute(PARAGRAPH_SCOPE_CTE + "SELECT hash,chat_id FROM scoped_paragraphs")
            if {tuple(item) for item in scoped} != {(pkeys[row["hash"]], row["chat_id"]) for row in paragraphs}:
                raise ValueError("段落会话归属校验失败")
            if db.execute("PRAGMA foreign_key_check").fetchone() or db.execute("PRAGMA quick_check").fetchone()[0] != "ok":
                raise RuntimeError("目标库外键或完整性检查失败")
            for digest, path in files.items():
                payload = path.read_bytes()
                if assets.content_hash(payload) != digest:
                    raise ValueError("缓存文件已变化")
                inspected = assets.inspect(payload)
                key = f"{digest}.{inspected.extension}"
                existed = (assets.assets_root / key).exists()
                asset_id, key = assets.publish(payload, inspected)
                if not existed:
                    published.callback(assets.delete, key)
                if key != images[digest]["storage_key"] or asset_id != images[digest]["asset_id"]:
                    raise ValueError("图片标识或文件类型不匹配")
                counts["image_files"] += 1
        published.pop_all()
    return dict(counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path, help="插件数据目录，必须包含旧 memory.db")
    parser.add_argument("--image-cache", type=Path, help="按内容哈希匹配的本地图片缓存目录")
    parser.add_argument("--apply", action="store_true", help="写入正式库，须先停用插件。默认只在临时目录试迁。")
    args = parser.parse_args()
    if args.apply:
        result = migrate(args.data_dir, args.data_dir / "a-memorix", args.image_cache)
    else:
        with TemporaryDirectory() as directory:
            result = migrate(args.data_dir, Path(directory), args.image_cache)
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
