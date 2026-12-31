"""持久化当前会话的图片绑定，按可见历史消息编号恢复。"""

from contextlib import closing
from typing import Dict, List, Optional
import json
import sqlite3

from ...common.paths import get_instance_root


def planner_history(
    session_id: str, *, anchor: str = "",
    images: Optional[List[str]] = None, paths: Optional[List[str]] = None, active: Optional[List[str]] = None,
) -> Dict[str, dict]:
    """按宿主历史锚点恢复，当前批次尚未保存时保留其图片绑定。"""
    path = get_instance_root() / "planner_history.sqlite3"
    if not path.exists() and not anchor:
        return {}
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("""CREATE TABLE IF NOT EXISTS planner_history (
            seq INTEGER PRIMARY KEY, session TEXT NOT NULL, anchor TEXT NOT NULL,
            kind TEXT NOT NULL, payload TEXT NOT NULL)""")
        db.execute("CREATE INDEX IF NOT EXISTS planner_session ON planner_history(session,seq)")
        if anchor:
            if not images:
                return {}
            encoded = json.dumps({"hashes": images, "paths": paths or []}, ensure_ascii=False)
            if len(encoded) > 64000:
                return {}
            db.execute("INSERT INTO planner_history(session,anchor,kind,payload) VALUES (?,?,?,?)",
                       (session_id, anchor, "images", encoded))
            db.execute("""DELETE FROM planner_history WHERE session=? AND kind=? AND seq NOT IN (
                SELECT seq FROM planner_history WHERE session=? AND kind=? ORDER BY seq DESC LIMIT ?)""",
                       (session_id, "images", session_id, "images", 200))
            return {}
        result = {}
        ids = set(active or [])
        stale = []
        for seq, mid, value in db.execute(
            "SELECT seq,anchor,payload FROM planner_history WHERE session=? AND kind='images' ORDER BY seq", (session_id,),
        ):
            if mid not in ids:
                stale.append((seq,))
                continue
            binding = json.loads(value)
            result[mid] = {"hashes": binding} if isinstance(binding, list) else binding
        if stale:
            db.executemany("DELETE FROM planner_history WHERE seq=?", stale)
        return result
