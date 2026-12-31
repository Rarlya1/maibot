"""相通组唯一数据来源。运行时读取快照，只展开当前会话直接所属的组。"""

from pydantic import BaseModel, Field, model_validator
from sqlalchemy import delete, update
from sqlmodel import select
from threading import RLock
from time import time
from typing import Any, Dict, List, Literal, Optional, Set, Tuple
from uuid import uuid4
import json

from ..common.database.database import get_db_session
from ..common.database.sharing_models import (
    SharingGroup,
    SharingGroupCapability,
    SharingGroupMember,
    SharingGroupMigration,
    SharingGroupRule,
)

CAPABILITIES = {"memory": "记忆"}
COLORS = ("#39845A", "#397FAE", "#B97132", "#9863A5", "#B45C6E", "#438E91")
_lock = RLock()
_snapshot: Optional[List[Dict[str, Any]]] = None


class MemberRule(BaseModel):
    platform: str = Field(min_length=1, max_length=100)
    item_id: str = Field(min_length=1, max_length=255)
    rule_type: Literal["group", "private", "all"] = "group"


class GroupInput(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    color: str = Field(pattern=r"^#[0-9a-fA-F]{6}$")
    note: str = Field(default="", max_length=4000)
    enabled: bool = True
    revision: Optional[int] = Field(default=None, ge=1)
    member_ids: List[str] = Field(default_factory=list)
    rules: List[MemberRule] = Field(default_factory=list)
    capabilities: Dict[str, bool] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_group(self) -> "GroupInput":
        self.name = self.name.strip()
        if not self.name:
            raise ValueError("相通组名称不能为空")
        if set(self.capabilities) - CAPABILITIES.keys():
            raise ValueError("未知的共享能力")
        if len(set(self.member_ids)) != len(self.member_ids):
            raise ValueError("成员不能重复")
        keys = [(rule.platform, rule.item_id, rule.rule_type) for rule in self.rules]
        if len(set(keys)) != len(keys):
            raise ValueError("成员规则不能重复")
        return self


def _load_snapshot() -> None:
    global _snapshot
    with get_db_session(auto_commit=False) as session:
        groups = session.exec(select(SharingGroup).order_by(SharingGroup.created_at, SharingGroup.id)).all()
        members = session.exec(select(SharingGroupMember)).all()
        rules = session.exec(select(SharingGroupRule)).all()
        capabilities = session.exec(select(SharingGroupCapability)).all()
        result = []
        for group in groups:
            data = group.model_dump()
            data["member_ids"] = [member.session_id for member in members if member.group_id == group.id]
            data["rules"] = [
                {"platform": rule.platform, "item_id": rule.item_id, "rule_type": rule.rule_type}
                for rule in rules
                if rule.group_id == group.id
            ]
            data["capabilities"] = {item.capability: item.enabled for item in capabilities if item.group_id == group.id}
            data["resolved_ids"] = sorted(data["member_ids"])
            result.append(data)
    _snapshot = result


def initialize(config: Optional[Dict[str, Any]] = None) -> None:
    """在同一事务中导入设置页的共享组及完成标记，保留独立管理的相通组。"""
    with _lock:
        if config is None:
            if _snapshot is None:
                _load_snapshot()
            return
        groups: List[List[str]] = []
        for line in config["memory_shared_groups"].splitlines():
            members = list(dict.fromkeys(m.strip() for m in line.replace("，", ",").split(",") if m.strip()))
            if len(members) >= 2:
                groups.append(members)
        global_enabled = config["memory_shared_enabled"]
        payload = json.dumps([groups, global_enabled], ensure_ascii=False)
        with get_db_session() as session:
            # SQLite 写锁使并行启动的宿主也只能导入一次。
            session.connection().exec_driver_sql("BEGIN IMMEDIATE")
            marker = session.get(SharingGroupMigration, "config-v1-complete")
            if marker is None or marker.payload != payload:
                links = session.exec(select(SharingGroupMigration).where(
                    SharingGroupMigration.source.like("memory:%")
                )).all()
                for link in links:
                    for model in (SharingGroupMember, SharingGroupRule, SharingGroupCapability):
                        session.execute(delete(model).where(model.group_id == link.group_id))
                    session.execute(delete(SharingGroup).where(SharingGroup.id == link.group_id))
                    session.delete(link)
                session.flush()
                now = time()
                for index, members in enumerate(groups):
                    group_id = str(uuid4())
                    session.add(SharingGroup(
                        id=group_id, name=f"记忆相通 {index + 1}", color=COLORS[index % len(COLORS)],
                        created_at=now, updated_at=now,
                    ))
                    session.flush()
                    session.add(SharingGroupCapability(group_id=group_id, capability="memory"))
                    for session_id in members:
                        session.add(SharingGroupMember(group_id=group_id, session_id=session_id, created_at=now))
                    session.add(SharingGroupMigration(
                        source=f"memory:{index}", group_id=group_id, payload=json.dumps(members), migrated_at=now,
                    ))
                if global_enabled:
                    now = time()
                    group_id = str(uuid4())
                    session.add(
                        SharingGroup(
                            id=group_id,
                            name="全部聊天的记忆",
                            color=COLORS[len(groups) % len(COLORS)],
                            created_at=now,
                            updated_at=now,
                        )
                    )
                    session.flush()
                    session.add(SharingGroupCapability(group_id=group_id, capability="memory"))
                    session.add(
                        SharingGroupRule(id=str(uuid4()), group_id=group_id, platform="*", item_id="*", rule_type="all")
                    )
                    session.add(
                        SharingGroupMigration(
                            source="memory:global", group_id=group_id, payload="true", migrated_at=now
                        )
                    )
                if marker is None:
                    session.add(SharingGroupMigration(source="config-v1-complete", payload=payload, migrated_at=now))
                else:
                    marker.payload = payload
                    marker.migrated_at = now
        _load_snapshot()


def list_groups() -> List[Dict[str, Any]]:
    """同步管理端调用，可初始化数据库；返回副本，避免调用方修改运行时快照。"""
    initialize()
    return json.loads(json.dumps(_snapshot))


def resolved_members(group: Dict[str, Any], session_ids: Set[str]) -> Set[str]:
    """AstrBot 的统一消息来源包含平台、消息类型与会话目标。"""
    ids = set(group["resolved_ids"])
    for session_id in session_ids:
        fields = session_id.split(":", 2)
        if len(fields) != 3:
            continue
        platform, message_type, target = fields
        if message_type not in ("FriendMessage", "GroupMessage"):
            continue
        kind = "private" if message_type == "FriendMessage" else "group"
        for rule in group["rules"]:
            if rule["rule_type"] not in ("all", kind):
                continue
            if rule["platform"] in ("*", platform) and rule["item_id"] in ("*", target):
                ids.add(session_id)
    return ids


def resolve_scope(session_id: Optional[str], capability: str, session_ids: Set[str]) -> Tuple[Set[str], bool]:
    result = {session_id} if session_id else set()
    if not session_id:
        return result, False
    if _snapshot is None:
        raise RuntimeError("相通组服务尚未初始化")
    for group in _snapshot:
        if not group["enabled"] or not group["capabilities"].get(capability, False):
            continue
        all_chats = any(rule == {"platform": "*", "item_id": "*", "rule_type": "all"} for rule in group["rules"])
        if all_chats:
            return result, True
        members = resolved_members(group, session_ids) if group["rules"] else group["resolved_ids"]
        # 判断的是原始请求会话，不能用不断扩大的 result 判断下一组。
        if session_id in members:
            result.update(members)
    return result, False


def save_group(data: GroupInput, group_id: Optional[str] = None) -> Dict[str, Any]:
    initialize()
    with _lock:
        current = next((group for group in _snapshot if group["id"] == group_id), None)
        if group_id is not None and current is None:
            raise KeyError(group_id)
        for session_id in data.member_ids:
            parts = session_id.split(":", 2)
            if len(parts) != 3 or not all(parts):
                raise ValueError(f"无效的会话标识：{session_id}")
        now = time()
        with get_db_session() as session:
            if group_id is None:
                group_id = str(uuid4())
                session.add(
                    SharingGroup(
                        id=group_id,
                        name=data.name,
                        color=data.color,
                        note=data.note,
                        enabled=data.enabled,
                        created_at=now,
                        updated_at=now,
                    )
                )
                session.flush()
            else:
                statement = (
                    update(SharingGroup)
                    .where(SharingGroup.id == group_id, SharingGroup.revision == data.revision)
                    .values(
                        name=data.name,
                        color=data.color,
                        note=data.note,
                        enabled=data.enabled,
                        updated_at=now,
                        revision=SharingGroup.revision + 1,
                    )
                )
                if session.execute(statement).rowcount != 1:
                    raise ValueError("相通组已被修改，请刷新后重试")
            for model in (SharingGroupMember, SharingGroupRule, SharingGroupCapability):
                session.execute(delete(model).where(model.group_id == group_id))
            for session_id in data.member_ids:
                session.add(SharingGroupMember(group_id=group_id, session_id=session_id, created_at=now))
            for rule in data.rules:
                session.add(SharingGroupRule(id=str(uuid4()), group_id=group_id, **rule.model_dump()))
            for capability, enabled in data.capabilities.items():
                session.add(SharingGroupCapability(group_id=group_id, capability=capability, enabled=enabled))
        _load_snapshot()
        return next(group for group in list_groups() if group["id"] == group_id)


def delete_group(group_id: str, revision: int) -> None:
    initialize()
    with _lock:
        with get_db_session() as session:
            session.connection().exec_driver_sql("BEGIN IMMEDIATE")
            group = session.get(SharingGroup, group_id)
            if group is None:
                raise KeyError(group_id)
            if group.revision != revision:
                raise ValueError("相通组已被修改，请刷新后重试")
            for model in (SharingGroupMember, SharingGroupRule, SharingGroupCapability):
                session.execute(delete(model).where(model.group_id == group_id))
            session.delete(group)
        _load_snapshot()
