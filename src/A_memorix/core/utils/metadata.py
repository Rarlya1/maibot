from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Dict, List


def coerce_metadata_dict(value: Any) -> Dict[str, Any]:
    """返回字典，如果输入值不是字典则返回空字典。"""
    if isinstance(value, Mapping):
        return dict(value)
    return {}


def paragraph_chat_ids(metadata: Dict[str, Any]) -> List[str]:
    """合并旧记录的单会话、会话列表和聊天流别名，保留写入顺序。"""
    owners: List[str] = []
    for key in ("chat_ids", "chat_id", "session_ids", "session_id", "stream_ids", "stream_id"):
        value = metadata.get(key)
        for item in value if isinstance(value, (list, tuple, set)) else [value]:
            token = str(item or "").strip()
            if token and token not in owners:
                owners.append(token)
    return owners


def paragraph_chat_metadata(metadata: Dict[str, Any], chat_id: str) -> Dict[str, Any]:
    """旧版混合字段没有可验证的归属，只投影明确属于该会话的元数据。"""
    owners = paragraph_chat_ids(metadata)
    if len(owners) <= 1 and (not owners or chat_id in owners):
        return dict(metadata)
    binding = metadata.get("dedup_chat_bindings", {}).get(chat_id, {})
    return {**binding, "chat_id": chat_id}
