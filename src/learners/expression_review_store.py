"""表达审核与人工恢复日志，使用插件实例的 SQLite 事务。"""

from datetime import datetime
from sqlite3 import Connection
from typing import Any, Dict, List, Optional
import json
import uuid

from ..common.logger import get_logger

logger = get_logger("expressor")

AI_REVIEW_EVENT = "ai_review"
MANUAL_RESCUE_EVENT = "manual_rescue"


def _append_log_entry(conn: Connection, session_id: str, entry: Dict[str, Any]) -> None:
    conn.execute("INSERT INTO expression_reviews(session_id,payload) VALUES (?,?)",
                 (session_id, json.dumps(entry, ensure_ascii=False)))
    conn.execute("DELETE FROM expression_reviews WHERE seq <= (SELECT MAX(seq)-2000 FROM expression_reviews)")


def append_ai_review_log(
    conn: Connection,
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
    """记录一次表达方式 AI 审核结果，供 WebUI 回看和人工救回。"""

    entry: Dict[str, Any] = {
        "id": uuid.uuid4().hex,
        "event": AI_REVIEW_EVENT,
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "expression_id": expression_id,
        "session_id": str(session_id or "").strip(),
        "passed": bool(passed),
        "reason": str(reason or "").strip(),
        "situation": str(situation or "").strip(),
        "style": str(style or "").strip(),
        "source": source,
    }
    if error:
        entry["error"] = str(error)

    _append_log_entry(conn, entry["session_id"], entry)
    logger.debug(
        "表达方式优化记录已写入 "
        f"passed={entry['passed']} "
        f"session_id={entry['session_id']} reason={entry['reason']}"
    )
    return entry


def append_manual_rescue_log(
    conn: Connection,
    session_id: str,
    *,
    review_log_id: str,
    expression_id: int,
) -> Dict[str, Any]:
    """记录一次从 AI 审核日志中人工恢复表达方式的操作。"""

    entry: Dict[str, Any] = {
        "id": uuid.uuid4().hex,
        "event": MANUAL_RESCUE_EVENT,
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "review_log_id": str(review_log_id),
        "expression_id": int(expression_id),
    }
    _append_log_entry(conn, session_id, entry)
    return entry


def read_review_log_entries(conn: Connection, session_id: str = "") -> List[Dict[str, Any]]:
    """过滤会话后按写入顺序倒排，同一秒内优先使用较新的记录。"""
    rows = conn.execute(
        "SELECT payload FROM expression_reviews WHERE ?='' OR session_id=? ORDER BY seq DESC",
        (session_id, session_id),
    )
    return [json.loads(row[0]) for row in rows]


def _rescue_by_review_id(entries: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    rescue_entries = [
        entry
        for entry in entries
        if entry.get("event") == MANUAL_RESCUE_EVENT and str(entry.get("review_log_id") or "").strip()
    ]
    rescues: Dict[str, Dict[str, Any]] = {}
    for rescue_entry in rescue_entries:
        review_log_id = str(rescue_entry.get("review_log_id") or "").strip()
        rescues.setdefault(review_log_id, rescue_entry)
    return rescues


def _with_rescue_state(entry: Dict[str, Any], rescue_entry: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    enriched_entry = dict(entry)
    enriched_entry["rescued"] = rescue_entry is not None
    enriched_entry["rescued_expression_id"] = rescue_entry.get("expression_id") if rescue_entry else None
    enriched_entry["rescued_at"] = rescue_entry.get("created_at") if rescue_entry else None
    return enriched_entry


def get_recent_ai_review_logs(
    conn: Connection,
    *,
    limit: int = 50,
    passed: Optional[bool] = None,
    session_id: str = "",
) -> List[Dict[str, Any]]:
    """返回最近的表达方式 AI 审核记录。"""

    entries = read_review_log_entries(conn, session_id.strip())
    rescues = _rescue_by_review_id(entries)
    review_entries = [
        entry
        for entry in entries
        if entry.get("event", AI_REVIEW_EVENT) == AI_REVIEW_EVENT and str(entry.get("id") or "").strip()
    ]

    if passed is not None:
        review_entries = [entry for entry in review_entries if bool(entry.get("passed")) is passed]

    normalized_limit = max(1, int(limit))
    return [
        _with_rescue_state(entry, rescues.get(str(entry.get("id"))))
        for entry in review_entries[:normalized_limit]
    ]


def get_ai_review_log(conn: Connection, review_log_id: str) -> Optional[Dict[str, Any]]:
    """按日志 ID 获取一条表达方式 AI 审核记录。"""

    normalized_id = str(review_log_id or "").strip()
    if not normalized_id:
        return None

    entries = read_review_log_entries(conn)
    rescues = _rescue_by_review_id(entries)
    for entry in entries:
        if entry.get("event", AI_REVIEW_EVENT) != AI_REVIEW_EVENT:
            continue
        if str(entry.get("id") or "").strip() == normalized_id:
            return _with_rescue_state(entry, rescues.get(normalized_id))
    return None
