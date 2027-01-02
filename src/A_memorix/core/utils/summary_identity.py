"""为摘要构造有明确身份、引用边界和日期分组的聊天窗口。"""

from __future__ import annotations

from datetime import datetime
from sqlmodel import select
from typing import Any, Dict, List, Sequence, Tuple
import json
import re

from .....astrbot_compat.adapters import memory
from ....chat.message_receive.message import SessionMessage
from ....common.data_models.message_component_data_model import (
    AtComponent,
    ByteComponent,
    FileComponent,
    ForwardNodeComponent,
    ReplyComponent,
    TextComponent,
)
from ....common.database.database import get_db_session
from ....common.database.database_model import Messages, PersonInfo
from ....person_info.person_info import get_person_id

IDENTITY_REFERENCE = re.compile(r"\[U\d+\]")
MAX_NESTING_DEPTH = 5


def observe_identity(
    store: Any,
    *,
    platform: str,
    user_id: str,
    aliases: List[str],
    group_id: str = "",
    refresh_profile: bool = False,
    message_platform: str = "",
) -> Dict[str, Any]:
    """身份按平台用户归一，完整会话仅用于记录人物的活跃范围。"""
    if not platform.strip() or not user_id.strip():
        raise ValueError("消息缺少真实的发送者 platform/user_id")
    stream_id = platform
    platform = stream_id.partition(":")[0].strip()
    person_id = get_person_id(platform, user_id)
    preferred_name = ""
    host = memory.plugin
    if host is not None and host.memory_scope.allowed(stream_id, user_id):
        existing = store.get_person_identity(person_id)
        if existing is None or refresh_profile:
            with get_db_session(auto_commit=False) as session:
                person = session.exec(select(PersonInfo).where(PersonInfo.person_id == person_id)).first()
                if person is not None:
                    preferred_name = person.person_name or ""
                    aliases = [*aliases, preferred_name, person.user_nickname]
                    cards = json.loads(person.group_cardname or "[]")
                    aliases.extend(card["group_cardname"] for card in cards if card["group_id"] == group_id)
                if (
                    existing is None and host.memory_config["memory_store_messages"]
                    and not host.memory_config["memory_filter_enabled"]
                ):
                    # 人物按平台实例归一，历史消息还要限定适配器类型和完整会话。
                    historical = session.exec(
                        select(Messages.user_nickname, Messages.user_cardname).where(
                            Messages.platform == (message_platform or platform),
                            Messages.session_id == stream_id,
                            Messages.user_id == user_id,
                        ).distinct()
                    ).all()
                    aliases = [*aliases, *(name for pair in historical for name in pair if name)]
    if refresh_profile:
        override = store.get_person_profile_alias_override(person_id)
        if override:
            aliases = [*aliases, *override["aliases"]]
    return store.observe_person_identity(
        stream_id=stream_id,
        person_id=person_id,
        platform=platform,
        user_id=user_id,
        aliases=aliases,
        group_id=group_id,
        preferred_name=preferred_name,
    )


class SummaryIdentityContext:
    def __init__(self, store: Any, messages: Sequence[SessionMessage]) -> None:
        self.store = store
        self.messages = list(messages)
        self.identities: Dict[str, Dict[str, Any]] = {}
        self.references: Dict[str, str] = {}
        self._message_index: Dict[Tuple[str, str, str], SessionMessage] = {}
        for message in self.messages:
            if not message.message_id:
                continue
            key = (message.platform, message.session_id, message.message_id)
            if key in self._message_index:
                raise ValueError("引用消息 ID 在当前聊天流中不唯一")
            self._message_index[key] = message

    def _identity(
        self,
        message: SessionMessage,
        user_id: str,
        nickname: str = "",
        cardname: str = "",
    ) -> str:
        group = message.message_info.group_info
        identity = observe_identity(
            self.store,
            platform=message.session_id,
            message_platform=message.platform,
            user_id=user_id,
            aliases=[nickname, cardname],
            group_id=group.group_id if group else "",
            refresh_profile=True,
        )
        person_id = identity["person_id"]
        if person_id not in self.references:
            reference = f"[U{len(self.references) + 1}]"
            self.references[person_id] = reference
        reference = self.references[person_id]
        # 引用的作者不继承当前发送者的机器人标记。
        is_bot = user_id == message.bot_user_id or (message.is_bot and user_id == message.sender_id)
        self.identities[reference] = {**identity, "is_bot": is_bot or self.identities.get(reference, {}).get("is_bot", False)}
        return reference

    @staticmethod
    def _data_text(text: str) -> str:
        # 用户正文不得伪造由程序分配的身份标记。
        return IDENTITY_REFERENCE.sub(lambda match: match[0].replace("[", "［").replace("]", "］"), text)

    def _reply(self, message: SessionMessage, component: ReplyComponent, depth: int) -> str:
        """引用单独成段：被引用正文不能再算作当前作者的自述。"""
        if depth >= MAX_NESTING_DEPTH:
            return "引用 [已达嵌套上限]"
        key = (message.platform, message.session_id, component.target_message_id)
        original = self._message_index.get(key)
        host = memory.plugin
        if (
            original is None and component.target_message_id and host is not None
            and host.memory_config["memory_store_messages"] and not host.memory_config["memory_filter_enabled"]
        ):
            with get_db_session(auto_commit=False) as session:
                matches = session.exec(select(Messages).filter_by(
                    platform=message.platform, session_id=message.session_id, message_id=component.target_message_id,
                ).limit(2)).all()
                if len(matches) > 1:
                    raise ValueError("引用消息 ID 在当前聊天流中不唯一")
                if matches:
                    original = SessionMessage.from_db_instance(matches[0])
                    self._message_index[key] = original
        if original is not None:
            sender = original.message_info.user_info
            author = self._identity(original, sender.user_id, sender.user_nickname, sender.user_cardname or "")
            components = original.raw_message.components
            if components:
                content = self._components(original, components, depth + 1, include_reply=False)
            else:
                content = self._data_text(original.processed_plain_text)
            date_note = " [原消息日期未知]"
            if original.received_at and message.received_at:
                original_date = datetime.fromtimestamp(original.received_at).date()
                date_note = (
                    f" [原消息日期：{original_date}]" if original_date != datetime.fromtimestamp(message.received_at).date() else ""
                )
        elif component.target_message_sender_id:
            author = self._identity(
                message,
                component.target_message_sender_id,
                component.target_message_sender_nickname or "",
                component.target_message_sender_cardname or "",
            )
            content = self._data_text(component.target_message_content or "")
            date_note = " [原消息日期未知]"
        else:
            author = "作者未核验"
            content = self._data_text(component.target_message_content or "原消息不可用")
            date_note = " [原消息日期未知]"
        return f"引用 {author}{date_note}：{json.dumps(content, ensure_ascii=False)}"

    def _components(
        self,
        message: SessionMessage,
        components: Sequence[Any],
        depth: int = 0,
        *,
        include_reply: bool = True,
    ) -> str:
        if depth > MAX_NESTING_DEPTH:
            return "[已达嵌套上限]"
        parts: List[str] = []
        for component in components:
            if isinstance(component, ReplyComponent):
                if include_reply:
                    parts.append(self._reply(message, component, depth))
            elif isinstance(component, TextComponent):
                parts.append(self._data_text(component.text))
            elif isinstance(component, AtComponent):
                reference = self._identity(
                    message,
                    component.target_user_id,
                    component.target_user_nickname or "",
                    component.target_user_cardname or "",
                )
                parts.append(f"@{reference}")
            elif isinstance(component, ForwardNodeComponent):
                nodes = []
                for node in component.forward_components:
                    author = (
                        self._identity(message, node.user_id, node.user_nickname or "", node.user_cardname or "")
                        if node.user_id
                        else "作者未核验"
                    )
                    content = self._components(message, node.content, depth + 1, include_reply=include_reply)
                    nodes.append(f"{author}：{json.dumps(content, ensure_ascii=False)}")
                parts.append("转发资料，非当前作者自述：" + " | ".join(nodes))
            elif isinstance(component, ByteComponent):
                parts.append(self._data_text(component.content or "[图片]"))
            elif isinstance(component, FileComponent):
                parts.append(self._data_text(component.to_plain_text()))
        return " ".join(parts).strip()

    def render(self) -> Tuple[str, str]:
        lines: List[str] = []
        current_date = ""
        for message in self.messages:
            sender = message.message_info.user_info
            author = self._identity(message, sender.user_id, sender.user_nickname, sender.user_cardname or "")
            stamp = datetime.fromtimestamp(message.received_at) if message.received_at else None
            date = stamp.strftime("%Y-%m-%d") if stamp else "未知日期"
            if date != current_date:
                lines.append(f"日期：{date}")
                current_date = date
            components = message.raw_message.components
            if components:
                body = self._components(
                    message, [item for item in components if not isinstance(item, ReplyComponent)],
                )
                quotes = [
                    self._reply(message, item, 0)
                    for item in components
                    if isinstance(item, ReplyComponent)
                ]
            else:
                # 早期落盘窗口只有渲染后的正文，至少保住作者边界。
                body = self._data_text(message.processed_plain_text)
                quotes = []
            clock = f"{stamp:%H:%M:%S}" if stamp else "--:--:--"
            line = f"[{clock}] {author}：{json.dumps(body, ensure_ascii=False)}"
            if quotes:
                line += " | " + " | ".join(quotes)
            lines.append(line)
        history = "\n".join(lines)
        # 全部历史称呼留在程序侧；模型只需看到窗口正文中实际出现的称呼。
        catalog = [
            {
                "ref": ref,
                "name": item["canonical_name"],
                "aliases": [alias for alias in item["aliases"] if alias in history],
                "is_bot": bool(item.get("is_bot")),
            }
            for ref, item in self.identities.items()
        ]
        return history, json.dumps(catalog, ensure_ascii=False, separators=(",", ":"))

    def restore_text(self, text: str) -> str:
        """模型只能引用已登记的短标记，程序恢复为跨窗口稳定的名称。"""

        def replace(match: re.Match[str]) -> str:
            if match[0] not in self.identities:
                raise ValueError(f"摘要返回了未登记的身份标记: {match[0]}")
            return str(self.identities[match[0]]["canonical_name"])

        return IDENTITY_REFERENCE.sub(replace, text)

    def metadata(self, texts: Sequence[str]) -> Dict[str, Any]:
        used = {match[0] for text in texts for match in IDENTITY_REFERENCE.finditer(text)}
        if used - self.identities.keys():
            raise ValueError("摘要包含未登记的身份标记")
        people = [self.identities[ref] for ref in self.identities if ref in used]
        return {
            "person_ids": [item["person_id"] for item in people],
            "identity_bindings": {item["canonical_name"]: item for item in people},
        }
