"""同一平台用户共用人物主档，群名片按群保存。"""

from datetime import datetime
from sqlalchemy.dialects.sqlite import insert
from sqlmodel import select
from typing import Optional, Union
import json

from ..common.database.database import get_db_session
from ..common.database.database_model import PersonInfo


def get_person_id(platform: str, user_id: Union[int, str]) -> str:
    """平台实例 ID 和完整统一消息来源都使用同一个平台前缀。"""
    platform = platform.partition(":")[0].strip()
    if not platform or not user_id:
        raise ValueError("人物身份缺少平台或用户 ID")
    return json.dumps([platform, str(user_id)], ensure_ascii=False, separators=(",", ":"))


class Person:
    @classmethod
    def register_person(
        cls,
        platform: str,
        user_id: str,
        nickname: str,
        group_id: Optional[str] = None,
        group_nick_name: Optional[str] = None,
    ) -> PersonInfo:
        """按真实发送者登记昵称与本群名片，保留人物名称和已有印象。"""
        platform = platform.partition(":")[0].strip()
        person_id = get_person_id(platform, user_id)
        now = datetime.now()
        statement = insert(PersonInfo).values(
            person_id=person_id, is_known=True, platform=platform, user_id=user_id,
            user_nickname=nickname, group_cardname="[]",
            know_counts=1, first_known_time=now, last_known_time=now,
        )
        changes = {"last_known_time": now, "know_counts": PersonInfo.know_counts + 1}
        if nickname:
            changes["user_nickname"] = nickname
        with get_db_session() as session:
            session.execute(statement.on_conflict_do_update(index_elements=["person_id"], set_=changes))
            person = session.exec(select(PersonInfo).where(PersonInfo.person_id == person_id)).one()
            if group_id and group_nick_name is not None:
                cards = [card for card in json.loads(person.group_cardname or "[]") if card["group_id"] != group_id]
                if group_nick_name:
                    cards.append({"group_id": group_id, "group_cardname": group_nick_name})
                person.group_cardname = json.dumps(cards, ensure_ascii=False)
            return person
