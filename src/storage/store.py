"""SQLite 功能库。长期记忆由独立的 A_memorix 内核管理。

- `high_frequency_terms` 各会话高频词。
- `expressions` 表达方式（situation -> style）。
- `jargons`    黑话词条与推断含义。
- `emojis`     表情包登记与语义标签。
- `emoji_vectors` 表情包标签的嵌入向量（按模型区分，换模型后重新计算）。

向量以 BLOB 存放，用 numpy 计算余弦相似度。数据量在单群场景下只有几千条，
不需要 faiss 索引；保留向量字段使得接入嵌入模型后无需迁移。
"""

from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple
import json
import numpy as np
import sqlite3
import threading
import time
import uuid

from ..common.feature_hooks import FeatureHooks

if TYPE_CHECKING:
    from ..learners.jargon_miner import JargonEvidenceMessageGroup

_SCHEMA = """
CREATE TABLE IF NOT EXISTS high_frequency_terms (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    chat_id TEXT NOT NULL,
    term TEXT NOT NULL,
    rank INTEGER NOT NULL,
    occurrence_count INTEGER NOT NULL,
    message_count INTEGER NOT NULL,
    frequency REAL NOT NULL,
    message_frequency REAL NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE(chat_id, term)
);
CREATE INDEX IF NOT EXISTS ix_high_frequency_terms_chat_rank ON high_frequency_terms(chat_id, rank);
CREATE INDEX IF NOT EXISTS ix_high_frequency_terms_updated_at ON high_frequency_terms(updated_at);

CREATE TABLE IF NOT EXISTS expression_reviews (
    seq INTEGER PRIMARY KEY,
    session_id TEXT NOT NULL,
    payload TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS expressions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    situation TEXT NOT NULL,
    style TEXT NOT NULL,
    checked INTEGER NOT NULL DEFAULT 0,
    modified_by TEXT,
    weight REAL NOT NULL DEFAULT 1.0,
    use_count INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL,
    UNIQUE(session_id, situation, style)
);

CREATE TABLE IF NOT EXISTS jargons (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    content TEXT NOT NULL,
    evidence_messages TEXT,
    meaning TEXT NOT NULL DEFAULT '',
    session_id_dict TEXT NOT NULL DEFAULT '{}',
    count INTEGER NOT NULL DEFAULT 0,
    is_jargon INTEGER,
    is_complete INTEGER NOT NULL DEFAULT 0,
    is_global INTEGER NOT NULL DEFAULT 0,
    last_inference_count INTEGER NOT NULL DEFAULT 0,
    created_by TEXT NOT NULL DEFAULT 'ai',
    created_timestamp REAL NOT NULL,
    updated_timestamp REAL NOT NULL,
    UNIQUE(content)
);

CREATE TABLE IF NOT EXISTS jargon_labels (
    jargon_id INTEGER PRIMARY KEY,
    label TEXT NOT NULL
);
CREATE VIEW IF NOT EXISTS scoped_jargons AS
    SELECT j.id, COALESCE(l.label, j.content) AS content, j.evidence_messages, j.meaning,
           j.session_id_dict, j.count, j.is_jargon, j.is_complete, j.is_global,
           j.last_inference_count, j.created_by, j.created_timestamp, j.updated_timestamp
    FROM jargons j LEFT JOIN jargon_labels l ON j.id=l.jargon_id;
CREATE TABLE IF NOT EXISTS jargon_sources (
    jargon_id INTEGER, session_id TEXT, message_id TEXT, body TEXT NOT NULL,
    PRIMARY KEY(jargon_id, session_id, message_id)
);

CREATE TABLE IF NOT EXISTS emojis (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    file_hash TEXT NOT NULL UNIQUE,
    path TEXT NOT NULL,
    emotion_tags TEXT NOT NULL DEFAULT '',
    content_tags TEXT NOT NULL DEFAULT '',
    registered INTEGER NOT NULL DEFAULT 0,
    use_count INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL,
    last_use_at REAL NOT NULL DEFAULT 0,
    no_file_flag INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS emoji_maintenance (
    file_hash TEXT PRIMARY KEY,
    is_banned INTEGER NOT NULL DEFAULT 0,
    vlm_processed INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS emoji_vectors (
    file_hash TEXT NOT NULL,
    axis TEXT NOT NULL,
    model TEXT NOT NULL DEFAULT '',
    vector BLOB NOT NULL,
    updated_at REAL NOT NULL,
    PRIMARY KEY (file_hash, axis)
);
"""


_EMOJI_RECORDS = """
SELECT e.*, COALESCE(m.is_banned, 0) AS is_banned, COALESCE(m.vlm_processed, 0) AS vlm_processed
FROM emojis e LEFT JOIN emoji_maintenance m USING(file_hash)
"""


# 「已确认黑话」判定，对齐上游 `effective_jargon_condition()`：
# `is_jargon.is_(True)` 且 `trim(meaning) != ""`。判成常规词汇与历史遗留的
# 「标了黑话但没有释义」都不算确认过的黑话。
# 「已确认黑话」判定，对齐上游 `effective_jargon_condition()`：
# `is_jargon IS TRUE` 且 `trim(meaning) != ""`。判成常规词汇（`is_jargon = 0`）
# 与尚未判定（`is_jargon IS NULL`）都不算确认过的黑话。
_EFFECTIVE_JARGON = "is_jargon = 1 AND TRIM(meaning) != ''"

# `is_jargon` 是上游的三态可空列（`NULL` = 尚未判定），因此 `None` 本身是有效
# 值；用它同时表示「不修改该列」就分不清两者，改用一个私有哨兵。
_KEEP = object()


def _jargon_status_conditions(status: str) -> str:
    """把管理页的状态筛选翻成 SQL 条件，对应上游 `jargon_status` 四选。

    `not_jargon` 对齐上游 `no_jargon_condition()`：`is_jargon` 为假、为 NULL、
    或标了黑话但释义为空，三者在页面上都归「无黑话」。
    `pending` 对齐上游 `col(Jargon.is_jargon).is_(None)`：从未推断过的词条。
    """
    if status == "confirmed":
        return _EFFECTIVE_JARGON
    if status == "not_jargon":
        return f"(is_jargon = 0 OR is_jargon IS NULL OR NOT COALESCE({_EFFECTIVE_JARGON}, 0))"
    if status == "manual":
        return "created_by = 'manual'"
    if status == "complete":
        return "is_complete = 1"
    if status == "pending":
        return "is_jargon IS NULL"
    return ""


def _split_tags(raw: str) -> list[str]:
    return [t for t in (raw or "").replace("，", ",").split(",") if t]


def _join_tags(tags) -> str:
    return ",".join(dict.fromkeys(str(t).strip() for t in tags or [] if str(t).strip()))


class MemoryStore:
    """表达、黑话和表情包功能库。

    单连接 + 写锁。插件是单进程内被并发调用的，SQLite 连接默认不允许跨线程
    共享，因此所有访问都在同一把锁内完成，并显式 `check_same_thread=False`。

    建库只执行 `_SCHEMA`（`CREATE TABLE IF NOT EXISTS`），**不做任何旧库
    自动迁移**：表结构改动一律由人工对现有库执行迁移，代码里不写兼容分支。
    """

    def __init__(self, db_path: Path):
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self.db_path = db_path.resolve()
        self.hooks = FeatureHooks()
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.executescript(_SCHEMA)
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # ========== 表达方式 ==========

    def upsert_expression(
        self,
        session_id: str,
        situation: str,
        style: str,
        *,
        checked: bool = False,
        modified_by: str | None = None,
    ) -> bool:
        """写入或加权。返回是否为新增。

        `checked` 与 `modified_by` 是两个独立口径，与上游 `Expression` 表一致：
        自检通过只记 `modified_by="ai"`，`checked` 仍为假；人工审核通过才
        `checked=1` 且 `modified_by="user"`。`modified_by` 可空，`None` 表示
        暂无修改来源，与上游 `SQLEnum(nullable=True)` 同义；「仅使用精选表达」
        读的是 `list_expressions(checked_only=True)`。
        """
        with self._lock:
            row = self._conn.execute(
                "SELECT id, weight FROM expressions"
                " WHERE session_id = ? AND situation = ? AND style = ?",
                (session_id, situation, style),
            ).fetchone()
            if row:
                self._conn.execute(
                    "UPDATE expressions SET weight = weight + 0.5,"
                    " checked = CASE WHEN modified_by = 'user' THEN checked ELSE ? END,"
                    " modified_by = CASE WHEN modified_by = 'user' THEN modified_by ELSE ? END WHERE id = ?",
                    (1 if checked else 0, modified_by, row["id"]),
                )
                self._conn.commit()
                return False
            self._conn.execute(
                "INSERT INTO expressions"
                " (session_id, situation, style, checked, modified_by, weight, created_at)"
                " VALUES (?, ?, ?, ?, ?, 1.0, ?)",
                (
                    session_id,
                    situation,
                    style,
                    1 if checked else 0,
                    modified_by,
                    time.time(),
                ),
            )
            self._conn.commit()
            return True

    def append_ai_review_log(
        self,
        *,
        session_id: str,
        situation: str,
        style: str,
        passed: bool,
        reason: str,
        source: str,
        expression_id: Optional[int] = None,
        error: Optional[str] = None,
    ) -> Dict[str, Any]:
        """记录一次表达方式 AI 审核结果，供 WebUI 回看。"""

        from ..learners.expression_review_store import append_ai_review_log

        with self._lock, self._conn:
            return append_ai_review_log(
                self._conn, session_id=session_id, situation=situation, style=style, passed=passed,
                reason=reason, source=source, expression_id=expression_id, error=error,
            )

    def get_recent_ai_review_logs(
        self, session_id: str = "", limit: int = 50, passed: Optional[bool] = None,
    ) -> List[dict]:
        """返回最近的表达方式 AI 审核记录，按日志 ID 关联人工恢复状态。"""
        from ..learners.expression_review_store import get_recent_ai_review_logs

        with self._lock:
            return get_recent_ai_review_logs(self._conn, session_id=session_id, limit=limit, passed=passed)

    def approve_expression_review_log(self, review_log_id: str) -> Dict[str, Any]:
        """从 AI 日志恢复原会话的表达，人工通过与恢复记录在同一事务写入。"""
        from ..learners.expression_review_store import append_manual_rescue_log, get_ai_review_log

        with self._lock, self._conn:
            log = get_ai_review_log(self._conn, review_log_id)
            if not log:
                raise ValueError("未找到审核日志")
            identity = (log["session_id"], log["situation"], log["style"])
            if not all(identity):
                raise ValueError("审核日志缺少会话或表达方式内容，无法恢复")
            existing = self._conn.execute(
                "SELECT id FROM expressions WHERE session_id=? AND situation=? AND style=?", identity,
            ).fetchone()
            if existing:
                expression_id = existing["id"]
                self._conn.execute("UPDATE expressions SET checked=1, modified_by='user' WHERE id=?", (expression_id,))
            else:
                expression_id = self._conn.execute(
                    "INSERT INTO expressions(session_id, situation, style, checked, modified_by, created_at)"
                    " VALUES (?, ?, ?, 1, 'user', ?)", (*identity, time.time()),
                ).lastrowid
            if log["rescued_expression_id"] != expression_id:
                append_manual_rescue_log(
                    self._conn, log["session_id"], review_log_id=log["id"], expression_id=expression_id,
                )
            data = self._conn.execute("SELECT * FROM expressions WHERE id=?", (expression_id,)).fetchone()
        message = "已设为人工审核通过" if existing else "已从 AI 审核日志救回表达方式并设为人工通过"
        return {"message": message, "data": dict(data)}

    def batch_review_expressions(self, items: List[dict]) -> Dict[str, Any]:
        """逐条返回审核结果。快速审核时只处理仍处于待审核状态的条目。"""
        results = []
        with self._lock, self._conn:
            for item in items:
                sql = ("UPDATE expressions SET checked=1, modified_by='user' WHERE id=?"
                       if item["approved"] else "DELETE FROM expressions WHERE id=?")
                if item.get("require_unchecked"):
                    sql += " AND checked=0"
                changed = self._conn.execute(sql, (item["id"],)).rowcount
                message = "通过" if item["approved"] else "拒绝并删除"
                results.append({"id": item["id"], "success": bool(changed),
                                "message": message if changed else "表达方式已删除或已审核"})
        succeeded = sum(result["success"] for result in results)
        return {"total": len(items), "succeeded": succeeded, "failed": len(items) - succeeded, "results": results}

    def list_expressions(self, session_id: str, checked_only: bool = False) -> list[dict]:
        """列出本会话的表达方式。

        `checked_only` 对齐上游 `_load_all_expression_candidates()`：要求
        `checked = 1` **且** `modified_by = 'user'`。只判 `checked` 会把自检
        通过的条目也算成精选，而这个开关的语义是「只用人工挑过的」。
        """
        sql = "SELECT * FROM expressions WHERE session_id = ?"
        if checked_only:
            sql += " AND checked = 1 AND modified_by = 'user'"
        with self._lock:
            rows = self._conn.execute(sql, (session_id,)).fetchall()
        return [dict(r) for r in rows]

    def _page(
        self,
        table: str,
        order_by: str,
        conditions: List[str],
        params: List,
        limit: int,
        offset: int,
        with_total: bool,
    ) -> List[dict] | Tuple[List[dict], int]:
        """按同一组条件取一页记录，并返回当前条件下的总条数。"""
        where = " WHERE " + " AND ".join(conditions) if conditions else ""
        with self._lock:
            rows = self._conn.execute(
                f"SELECT * FROM {table}{where} ORDER BY {order_by} LIMIT ? OFFSET ?",
                [*params, limit, offset],
            ).fetchall()
            items = [dict(r) for r in rows]
            if not with_total:
                return items
            total = self._conn.execute(
                f"SELECT COUNT(*) FROM {table}{where}", params
            ).fetchone()[0]
        return items, total

    def all_expressions(
        self,
        session_id: str = "",
        limit: int = 500,
        review_filter: str = "all",
        *,
        search: str = "",
        offset: int = 0,
        with_total: bool = False,
        order: str = "usage",
        exclude_ids: Optional[List[int]] = None,
    ) -> List[dict] | Tuple[List[dict], int]:
        """跨会话列出表达方式，供管理页浏览。

        `session_id` 非空时只看该会话。列表页需要「全部会话」视图，因此这里
        不再按会话强隔离，管理动作的鉴权由调用方负责。

        `review_filter` 对齐上游 `apply_expression_list_review_filter()`：
        `user_checked` 要 `checked = 1` **且** `modified_by = 'user'`（自检通过
        只写 `modified_by = 'ai'`、`checked` 仍为假，只判 `checked` 会把 AI
        自检的条目算成人工精选）；`unchecked` 只看 `checked = 0`。筛选放在
        SQL 里做：先按 limit 截断再在 Python 里过滤，会把排在后面的条目整批漏掉。

        `with_total` 为真时同时返回当前筛选条件下的总条数，供分页使用。
        """
        conditions: List[str] = []
        params: List = []
        if session_id:
            conditions.append("session_id = ?")
            params.append(session_id)
        if search:
            conditions.append("(instr(lower(situation), lower(?)) OR instr(lower(style), lower(?)))")
            params.extend((search, search))
        if review_filter == "user_checked":
            conditions.append("checked = 1 AND modified_by = 'user'")
        elif review_filter == "unchecked":
            conditions.append("checked = 0")
        elif review_filter == "passed":
            conditions.append("checked = 1")
        if exclude_ids:
            conditions.append("id NOT IN (" + ",".join("?" for _ in exclude_ids) + ")")
            params.extend(exclude_ids)
        orders = {"usage": "use_count DESC, id DESC", "latest": "created_at DESC, id DESC", "random": "random()"}
        return self._page("expressions", orders[order], conditions, params, limit, offset, with_total)

    def expression_stats(self) -> dict:
        """表达方式统计，对齐上游 `get_expression_stats()`。

        上游还返回 `chat_count` 与 `top_chats`（按会话分组计数），插件页面没有
        按会话分组的统计视图，仅返回页面与人工审核使用的统计。
        """
        week_ago = time.time() - 7 * 86400
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*) AS total,"
                " SUM(checked=0) AS unchecked, SUM(checked=1) AS passed,"
                " SUM(checked=1 AND modified_by='user') AS user_checked,"
                " SUM(checked=1 AND modified_by='ai') AS ai_checked,"
                " SUM(CASE WHEN created_at >= ? THEN 1 ELSE 0 END) AS recent_7days"
                " FROM expressions",
                (week_ago,),
            ).fetchone()
        return {key: int(value or 0) for key, value in dict(row).items()}

    def set_expression_checked(self, ids: list[int], checked: bool) -> int:
        """批量设置表达方式的审核状态，返回受影响条数。

        通过时把 `modified_by` 记为 `user`、撤销时清空，与上游
        `PATCH /expression/{id}/review-status` 一致：`_load_all_expression_candidates()`
        在「仅使用精选表达」下要求两者同时成立，只改 `checked` 的话用户在面板上
        点了通过却依然不会被注入。
        """
        if not ids:
            return 0
        # 撤销时写 `NULL` 而不是空串：上游 `modified_by` 是可空枚举，`NULL`
        # 才表示「暂无修改来源」，空串会让三态退化成四态。
        modified_by = "user" if checked else None
        with self._lock:
            cur = self._conn.executemany(
                "UPDATE expressions SET checked = ?, modified_by = ? WHERE id = ?",
                [(1 if checked else 0, modified_by, i) for i in ids],
            )
            self._conn.commit()
            return cur.rowcount

    def delete_expressions(self, ids: list[int]) -> int:
        if not ids:
            return 0
        with self._lock:
            cur = self._conn.executemany(
                "DELETE FROM expressions WHERE id = ?", [(i,) for i in ids]
            )
            self._conn.commit()
            return cur.rowcount

    def bump_expression_use(self, ids: list[int]) -> None:
        if not ids:
            return
        with self._lock:
            self._conn.executemany(
                "UPDATE expressions SET use_count = use_count + 1 WHERE id = ?",
                [(i,) for i in ids],
            )
            self._conn.commit()

    # ========== 黑话 ==========

    @staticmethod
    def _session_counts(raw: str) -> dict[str, int]:
        """解析 `session_id_dict`，坏数据一律当空字典。

        上游该列是 `{"session_id": count, ...}` 的 JSON 文本，一条词条可同时
        属于多个会话；坏值不该让整次学习崩掉，按空字典处理等于「本批不计入」。
        """
        try:
            data = json.loads(raw or "{}")
        except Exception:
            return {}
        if not isinstance(data, dict):
            return {}
        return {str(k): int(v or 0) for k, v in data.items()}

    def jargon_session_ids(self, row: dict) -> list[str]:
        """取一条黑话归属的会话列表，供管理页展示。"""
        return list(self._session_counts(row["session_id_dict"]))

    def upsert_jargon(
        self,
        session_id: str,
        content: str,
        meaning: str = "",
        *,
        evidence: list[str] | None = None,
        sources: Optional[List[Tuple[str, str]]] = None,
        evidence_groups: Optional[List["JargonEvidenceMessageGroup"]] = None,
    ) -> dict:
        """登记一条黑话，返回该词条的最新状态。

        完整对齐上游 `Jargon` 模型的写入语义（`process_extracted_entries()` 与
        `_update_jargon()`）：同一个词条再次出现时不新增行，而是把 `count`
        加一并合并证据与 `session_id_dict` 里的会话计数；`meaning` 为空时保留
        旧值，避免一次推断失败把已有含义冲掉。

        `created_by` 为 `manual` 的词条原样返回、不做任何改动，对齐上游
        `_update_jargon()` 开头的早退：人工固定的释义不该因为群里又出现一次
        就被改写，出现次数也不该再涨。
        """
        now = time.time()
        with self._lock, self._conn:
            existing = self._conn.execute("SELECT * FROM scoped_jargons WHERE content=?", (content,)).fetchall()
            row = next((r for r in existing if set(self._session_counts(r["session_id_dict"])) == {session_id}), None)
            if row and row["created_by"] == "manual":
                return dict(row)
            previous = json.loads(row["evidence_messages"]) if row and row["evidence_messages"] else []
            groups = [item for item in previous if isinstance(item, list)]
            if evidence_groups:
                # 旧来源表按会话记录正文，没有独立的窗口边界。
                if row and not groups:
                    platform = evidence_groups[0][0]["platform"]
                    prior = self.jargon_sources(row["id"], session_id)
                    if prior:
                        groups.append([{"platform": platform, "message_id": item["message_id"]} for item in prior])
                for group in evidence_groups:
                    if group not in groups:
                        groups.append(group)
            merged = self._merge_evidence([item for item in previous if isinstance(item, str)], evidence, groups)
            if row:
                jargon_id = row["id"]
                self._conn.execute(
                    "UPDATE jargons SET count=count+1,meaning=?,evidence_messages=?,session_id_dict=?,updated_timestamp=? WHERE id=?",
                    (meaning or row["meaning"], merged, json.dumps({session_id: row["count"] + 1}), now, jargon_id),
                )
            else:
                # 老表的 content 全库唯一。同词异义用独立记录，标签只用于展示和检索。
                key = uuid.uuid4().hex if existing else content
                jargon_id = self._conn.execute(
                    "INSERT INTO jargons (content,meaning,session_id_dict,count,is_jargon,evidence_messages,created_timestamp,updated_timestamp)"
                    " VALUES (?,?,?,1,0,?,?,?)",
                    (key, meaning, json.dumps({session_id: 1}), merged, now, now),
                ).lastrowid
                if existing:
                    self._conn.execute("INSERT INTO jargon_labels VALUES (?,?)", (jargon_id, content))
            if sources:
                self._conn.executemany("INSERT OR IGNORE INTO jargon_sources VALUES (?,?,?,?)",
                                       [(jargon_id, session_id, mid, body) for mid, body in sources])
                self._conn.execute("""DELETE FROM jargon_sources WHERE jargon_id=? AND rowid NOT IN
                    (SELECT rowid FROM jargon_sources WHERE jargon_id=? ORDER BY rowid DESC LIMIT 35)""",
                                   (jargon_id, jargon_id))
            return self.get_jargon(jargon_id)

    def jargon_sources(self, jargon_id: int, session_id: str) -> List[dict]:
        with self._lock:
            return [dict(r) for r in self._conn.execute(
                "SELECT message_id, body FROM jargon_sources WHERE jargon_id=? AND session_id=? ORDER BY rowid",
                (jargon_id, session_id),
            )]

    @staticmethod
    def _merge_evidence(
        merged: List[str], incoming: Optional[List[str]], groups: List["JargonEvidenceMessageGroup"], limit: int = 35,
    ) -> str:
        """保留旧库的空行分组和按真实消息编号保存的证据组。

        来源表保留 35 条正文，约五个完整的前后文窗口。一个窗口内的消息不能
        拆分为不同的片段，缺失正文的组在推断前按组剔除。
        """
        # 只有确实追加了新行才补分组占位，否则重复批次会在末尾留一串空串。
        appended = False
        for line in incoming or []:
            text = str(line or "").strip()
            if text and text not in merged:
                if not appended and merged and merged[-1] != "":
                    merged.append("")
                merged.append(text)
                appended = True
        # 裁掉最旧的部分后，开头可能残留一个分组占位，去掉它免得第一组被误判为空。
        trimmed = merged[-limit:]
        while trimmed and trimmed[0] == "":
            trimmed.pop(0)
        return json.dumps([*trimmed, *groups[-limit:]], ensure_ascii=False)

    def get_jargon(self, jargon_id: int) -> dict | None:
        """按 id 取单条黑话，推断时用来读累积的证据与上一次含义。"""
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM scoped_jargons WHERE id = ?", (jargon_id,)
            ).fetchone()
        return dict(row) if row else None

    def _scoped_jargons(self, rows: List[sqlite3.Row], session_id: str) -> List[dict]:
        from ..config.config import global_config

        visible = {session_id}
        for line in global_config.jargon.jargon_groups.splitlines():
            group = {item.strip() for item in line.split(",") if item.strip()}
            if session_id in group:
                visible.update(group)
        result = {}
        for row in rows:
            owners = set(self._session_counts(row["session_id_dict"]))
            if not row["is_global"] and not (owners and owners <= visible):
                continue
            item = dict(row)
            if owners != {session_id}:
                item.pop("evidence_messages", None)
            if item["content"] not in result or owners == {session_id}:
                result[item["content"]] = item
        return list(result.values())

    def list_jargons(self, session_id: str) -> list[dict]:
        """本会话可见的词条，供学习时补回已知词条与注入侧取候选。

        只在显式共享组和全局词条之间共享释义，不共享推断证据。
        """
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM scoped_jargons ORDER BY count DESC, id DESC"
            ).fetchall()
        return self._scoped_jargons(rows, session_id)

    def list_injectable_jargons(self, session_id: str) -> list[dict]:
        """可注入的黑话：三段式判定为黑话且已有含义。

        对齐上游 `_load_scoped_jargon_candidates()` 的过滤条件
        （`is_jargon.is_(True)` 且 `meaning != ""`）：一个词被判定为常规词汇时
        不该再去「解释」它，没有释义的条目也没有可注入的内容。
        """
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM scoped_jargons WHERE is_jargon = 1 AND meaning != ''"
                " ORDER BY count DESC, id DESC"
            ).fetchall()
        return self._scoped_jargons(rows, session_id)

    def all_jargons(
        self,
        limit: int = 500,
        status: str = "",
        *,
        session_id: str = "",
        search: str = "",
        offset: int = 0,
        with_total: bool = False,
    ) -> List[dict] | Tuple[List[dict], int]:
        """跨会话列出黑话，供管理页浏览。

        `status` 对齐上游 `apply_jargon_list_filters()` 的 `jargon_status`：
        `confirmed` 是「已确认黑话」（`is_jargon=1` 且释义非空），`not_jargon`
        是否定与历史遗留空释义记录，`manual` 是人工固定，`complete` 是推断完成。
        不传则全部返回——管理页要能翻到未判定的候选，不能只给确认过的。

        `with_total` 为真时同时返回当前筛选条件下的总条数，供分页使用。
        """
        conditions = []
        params = []
        if status_filter := _jargon_status_conditions(status):
            conditions.append(status_filter)
        if search:
            conditions.append("(instr(lower(content), lower(?)) OR instr(lower(meaning), lower(?)))")
            params.extend((search, search))
        if session_id:
            # 对齐上游 build_session_id_dict_filter，按带引号的完整 JSON 键匹配。
            tokens = list(dict.fromkeys((json.dumps(session_id), json.dumps(session_id, ensure_ascii=False))))
            conditions.append("(" + " OR ".join("instr(session_id_dict, ?)" for _ in tokens) + ")")
            params.extend(tokens)
        return self._page(
            "scoped_jargons", "count DESC, id DESC", conditions, params, limit, offset, with_total
        )

    def jargon_stats(self) -> dict:
        """黑话统计，口径逐项对齐上游 `JargonStatsResponse`。"""
        with self._lock:
            row = self._conn.execute(
                "SELECT"
                " COUNT(*) AS total,"
                f" SUM(CASE WHEN {_EFFECTIVE_JARGON} THEN 1 ELSE 0 END) AS confirmed,"
                f" SUM(CASE WHEN NOT COALESCE({_EFFECTIVE_JARGON}, 0) THEN 1 ELSE 0 END)"
                "   AS not_jargon,"
                " SUM(CASE WHEN created_by = 'manual' THEN 1 ELSE 0 END) AS manual,"
                " SUM(CASE WHEN is_global = 1 THEN 1 ELSE 0 END) AS global_count,"
                " SUM(CASE WHEN is_complete = 1 THEN 1 ELSE 0 END) AS complete,"
                " SUM(CASE WHEN is_jargon IS NULL THEN 1 ELSE 0 END) AS pending"
                " FROM jargons"
            ).fetchone()
        return {key: int(value or 0) for key, value in dict(row).items()}

    def set_jargon_evidence_messages(
        self,
        jargon_id: int,
        evidence_messages: Optional[str],
        *,
        expected_timestamp: Optional[float] = None,
    ) -> bool:
        """写回清理后的黑话证据消息引用，跳过人工记录。"""
        where = "id = ? AND created_by != 'manual'"
        params: list = [evidence_messages, time.time(), jargon_id]
        if expected_timestamp is not None:
            where += " AND updated_timestamp = ?"
            params.append(expected_timestamp)
        with self._lock:
            cur = self._conn.execute(
                f"UPDATE jargons SET evidence_messages = ?, updated_timestamp = ? WHERE {where}",
                params,
            )
            self._conn.commit()
        return cur.rowcount > 0

    def update_jargon(
        self,
        jargon_id: int,
        meaning: str,
        *,
        is_jargon: bool | None = _KEEP,
        is_global: Optional[bool] = None,
        created_by: str | None = None,
        last_inference_count: Optional[int] = None,
        expected_timestamp: Optional[float] = None,
    ) -> dict | None:
        """写入推断结论或人工编辑结果，返回更新后的记录，不存在时返回 `None`。

        `is_jargon` 对齐上游可空 `BOOLEAN`：传 `True` / `False` 是判定结论，
        传 `None` 写入「尚未判定」，不传则不动该列。因此用 `_KEEP` 哨兵与
        `None` 区分——若沿用「`None` 即不改」，就没法把一条记录退回未判定态。
        `created_by` 同理，只在管理页固定 / 取消固定释义时传 `manual` / `ai`。
        模型推断以启动时的时间戳为条件，同时写入结论和次数，不覆盖后续人工编辑。
        """
        assignments = ["meaning = ?", "updated_timestamp = ?"]
        params: list = [meaning, time.time()]
        if is_global is not None:
            assignments.append("is_global = ?")
            params.append(is_global)
        if is_jargon is not _KEEP:
            assignments.append("is_jargon = ?")
            params.append(None if is_jargon is None else (1 if is_jargon else 0))
        if created_by is not None:
            assignments.append("created_by = ?")
            params.append(created_by)
        if last_inference_count is not None:
            assignments.extend(["last_inference_count = ?", "is_complete = ?"])
            params.extend([last_inference_count, last_inference_count >= 100])
        where = "id = ?"
        params.append(jargon_id)
        if expected_timestamp is not None:
            where += " AND created_by != 'manual' AND updated_timestamp = ?"
            params.append(expected_timestamp)
        with self._lock:
            cur = self._conn.execute(
                f"UPDATE jargons SET {', '.join(assignments)} WHERE {where}", params
            )
            self._conn.commit()
            if not cur.rowcount:
                return None
            row = self._conn.execute(
                "SELECT * FROM scoped_jargons WHERE id = ?", (jargon_id,)
            ).fetchone()
        return dict(row) if row else None

    def set_jargon_status(self, ids: list[int], is_jargon: bool) -> int:
        """批量设置「是否黑话」，返回受影响条数。

        对齐上游 `batch_set_jargon_status()`：只改 `is_jargon` 与更新时间，
        不动 `meaning` 与 `created_by`。
        """
        if not ids:
            return 0
        with self._lock:
            cur = self._conn.executemany(
                "UPDATE jargons SET is_jargon = ?, updated_timestamp = ? WHERE id = ?",
                [(1 if is_jargon else 0, time.time(), i) for i in ids],
            )
            self._conn.commit()
            return cur.rowcount

    def delete_jargons(self, ids: list[int]) -> int:
        if not ids:
            return 0
        with self._lock:
            for table in ("jargon_sources", "jargon_labels"):
                self._conn.executemany(f"DELETE FROM {table} WHERE jargon_id = ?", [(i,) for i in ids])
            cur = self._conn.executemany(
                "DELETE FROM jargons WHERE id = ?", [(i,) for i in ids]
            )
            self._conn.commit()
            return cur.rowcount

    # ========== 表情包 ==========

    def upsert_emoji(
        self,
        file_hash: str,
        path: str,
        *,
        emotion_tags: list[str] | None = None,
        content_tags: list[str] | None = None,
        registered: bool = False,
    ) -> bool:
        with self._lock:
            row = self._conn.execute(
                "SELECT id FROM emojis WHERE file_hash = ?", (file_hash,)
            ).fetchone()
            if row:
                self._conn.execute(
                    "UPDATE emojis SET path = ?, no_file_flag = 0, registered = MAX(registered, ?) WHERE id = ?",
                    (path, registered, row["id"]),
                )
                if emotion_tags is not None or content_tags is not None:
                    self.update_emoji_tags(file_hash, emotion_tags=emotion_tags, content_tags=content_tags)
                self._conn.commit()
                return False
            self._conn.execute(
                "INSERT INTO emojis"
                " (file_hash, path, emotion_tags, content_tags, registered, created_at)"
                " VALUES (?, ?, ?, ?, ?, ?)",
                (
                    file_hash,
                    path,
                    _join_tags(emotion_tags),
                    _join_tags(content_tags),
                    1 if registered else 0,
                    time.time(),
                ),
            )
            self._conn.commit()
            return True

    def list_emojis(self, registered_only: bool = False) -> list[dict]:
        sql = _EMOJI_RECORDS
        if registered_only:
            sql += " WHERE registered = 1 AND COALESCE(m.is_banned, 0) = 0"
        sql += " ORDER BY use_count DESC, created_at DESC"
        with self._lock:
            rows = self._conn.execute(sql).fetchall()
        result = []
        for row in rows:
            item = dict(row)
            item["emotion_tags"] = _split_tags(item["emotion_tags"])
            item["content_tags"] = _split_tags(item["content_tags"])
            result.append(item)
        return result

    def get_emoji(self, file_hash: str) -> dict | None:
        with self._lock:
            row = self._conn.execute(
                _EMOJI_RECORDS + " WHERE e.file_hash = ?", (file_hash,)
            ).fetchone()
        if not row:
            return None
        item = dict(row)
        item["emotion_tags"] = _split_tags(item["emotion_tags"])
        item["content_tags"] = _split_tags(item["content_tags"])
        return item

    def bump_emoji_use(self, file_hash: str) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE emojis SET use_count = use_count + 1, last_use_at = ?"
                " WHERE file_hash = ?",
                (time.time(), file_hash),
            )
            self._conn.commit()

    def delete_emoji(self, file_hash: str) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM emojis WHERE file_hash = ?", (file_hash,))
            self._conn.execute("DELETE FROM emoji_maintenance WHERE file_hash = ?", (file_hash,))
            # 向量与记录同生共死：留下孤儿向量会让语义匹配挑到已删的表情
            self._conn.execute(
                "DELETE FROM emoji_vectors WHERE file_hash = ?", (file_hash,)
            )
            self._conn.commit()

    def set_emoji_no_file(self, file_hash: str, flag: bool) -> None:
        """标记记录的本地文件是否已不存在。

        对应 MaiBot 的 `Images.no_file_flag`：先标记再等第二段保留期，
        避免每轮清理都重新 stat 一遍磁盘。
        """
        with self._lock:
            self._conn.execute(
                "UPDATE emojis SET no_file_flag = ? WHERE file_hash = ?",
                (1 if flag else 0, file_hash),
            )
            self._conn.commit()

    def set_emoji_maintenance(
        self, file_hash: str, *, banned: bool | None = None, processed: bool | None = None,
    ) -> bool:
        """禁用与注销在同一事务完成，解除禁用不自动恢复发送。"""
        with self._lock, self._conn:
            row = self._conn.execute("SELECT 1 FROM emojis WHERE file_hash = ?", (file_hash,)).fetchone()
            if not row:
                return False
            self._conn.execute(
                "INSERT INTO emoji_maintenance(file_hash, is_banned, vlm_processed)"
                " VALUES (?, COALESCE(?,0), COALESCE(?,0)) ON CONFLICT(file_hash) DO UPDATE SET"
                " is_banned=COALESCE(?,is_banned), vlm_processed=COALESCE(?,vlm_processed)",
                (file_hash, banned, True if banned else processed, banned, True if banned else processed),
            )
            if banned:
                self._conn.execute("UPDATE emojis SET registered=0 WHERE file_hash=?", (file_hash,))
            return True

    def set_emoji_registered(self, file_hash: str, registered: bool, *, replace_hash: Optional[str] = None) -> bool:
        """注册或取消注册表情。替换时同时校验两张表情，避免模型等待期间的变更造成误注销。"""
        with self._lock, self._conn:
            condition = "file_hash = ? AND NOT EXISTS (SELECT 1 FROM emoji_maintenance WHERE file_hash = ? AND is_banned=1)"
            params = [registered, file_hash, file_hash]
            if replace_hash is not None:
                condition += " AND registered=0 AND EXISTS (SELECT 1 FROM emojis WHERE file_hash=? AND registered=1)"
                params.append(replace_hash)
            cur = self._conn.execute(f"UPDATE emojis SET registered = ? WHERE {condition}", params)
            if not cur.rowcount:
                return False
            processed = [(file_hash,)]
            if replace_hash is not None:
                self._conn.execute("UPDATE emojis SET registered=0 WHERE file_hash=?", (replace_hash,))
                processed.append((replace_hash,))
            self._conn.executemany(
                "INSERT INTO emoji_maintenance(file_hash,vlm_processed) VALUES (?,1)"
                " ON CONFLICT(file_hash) DO UPDATE SET vlm_processed=1", processed,
            )
            return True

    def update_emoji_tags(
        self,
        file_hash: str,
        *,
        emotion_tags: list[str] | None = None,
        content_tags: list[str] | None = None,
    ) -> bool:
        """改写标签。传 `None` 表示该字段保持不变。"""
        sets = []
        params: list = []
        if emotion_tags is not None:
            sets.append("emotion_tags = ?")
            params.append(_join_tags(emotion_tags))
        if content_tags is not None:
            sets.append("content_tags = ?")
            params.append(_join_tags(content_tags))
        if not sets:
            return False
        params.append(file_hash)
        with self._lock, self._conn:
            cur = self._conn.execute(
                f"UPDATE emojis SET {', '.join(sets)} WHERE file_hash = ?", params
            )
            self._conn.execute("DELETE FROM emoji_vectors WHERE file_hash = ?", (file_hash,))
            return cur.rowcount > 0

    # ========== 表情包向量 ==========

    def emoji_vectors(self, axis: str, model: str) -> Dict[str, np.ndarray]:
        """取某个维度上已算好的表情标签向量，供语义匹配打分。"""
        with self._lock:
            rows = self._conn.execute(
                "SELECT file_hash, vector FROM emoji_vectors WHERE axis = ? AND model = ?", (axis, model)
            ).fetchall()
        return {
            row["file_hash"]: np.frombuffer(row["vector"], dtype=np.float32)
            for row in rows
        }

    def emoji_vector_models(self, axis: str) -> dict[str, str]:
        """某个维度上每个表情的向量是由哪个嵌入模型算的。"""
        with self._lock:
            rows = self._conn.execute(
                "SELECT file_hash, model FROM emoji_vectors WHERE axis = ?", (axis,)
            ).fetchall()
        return {row["file_hash"]: row["model"] for row in rows}

    def set_emoji_vector(
        self, file_hash: str, axis: str, model: str, vector: np.ndarray
    ) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO emoji_vectors"
                " (file_hash, axis, model, vector, updated_at) VALUES (?, ?, ?, ?, ?)",
                (
                    file_hash,
                    axis,
                    model,
                    np.asarray(vector, dtype=np.float32).tobytes(),
                    time.time(),
                ),
            )
            self._conn.commit()

    def session_ids(self) -> list[str]:
        """所有出现过学习内容的会话 id，供管理页做筛选下拉。

        表达按 `session_id` 单列存，黑话存在 `session_id_dict` 里，因此后者要
        在 Python 侧展开。
        """
        with self._lock:
            rows = self._conn.execute(
                "SELECT session_id FROM expressions ORDER BY session_id"
            ).fetchall()
            jargon_rows = self._conn.execute(
                "SELECT session_id_dict FROM jargons"
            ).fetchall()
        ids = {r["session_id"] for r in rows}
        for row in jargon_rows:
            ids.update(self._session_counts(row["session_id_dict"]))
        return sorted(ids)

    def unregistered_emojis(self) -> list[dict]:
        """未注册的记录，供缓存清理判断是否过期。"""
        with self._lock:
            rows = self._conn.execute(
                _EMOJI_RECORDS + " WHERE registered = 0 AND COALESCE(m.is_banned, 0) = 0"
            ).fetchall()
        result = []
        for row in rows:
            item = dict(row)
            item["emotion_tags"] = _split_tags(item["emotion_tags"])
            item["content_tags"] = _split_tags(item["content_tags"])
            result.append(item)
        return result

    def stats(self) -> dict:
        with self._lock:
            counts = {}
            for table in ("expressions", "jargons", "emojis"):
                counts[table] = self._conn.execute(
                    f"SELECT COUNT(*) AS n FROM {table}"
                ).fetchone()["n"]
        return counts


def dumps(obj) -> str:
    """稳定的 JSON 序列化，用于日志与视图。"""
    return json.dumps(obj, ensure_ascii=False, default=str)
