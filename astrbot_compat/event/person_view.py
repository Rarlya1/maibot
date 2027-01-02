"""把宿主事件转成上游 `SessionMessage` 的人物视图。

`maisaka/` 侧的画像候选只认上游字段：`message_info.user_info` 的
`user_id` / `user_nickname` / `user_cardname`，以及 `raw_message.components`
里的 `AtComponent` / `ReplyComponent`。插件拿到的是 AstrBot 的
`AstrMessageEvent`，组件字段也不同（`At.qq` / `At.name`、
`Reply.sender_id` / `Reply.sender_nickname`）。

转换放在兼容层而不是 `maisaka/`：上游那半边职责属于消息接入，插件里对应的
位置就是 `astrbot_compat/event/`。`maisaka/` 因此不必 import 宿主组件类型。
"""

from astrbot.api.event import AstrMessageEvent
from astrbot.api.message_components import At, Face, File, Forward, Image, Node, Nodes, Plain, Record, Reply
from typing import Callable, List, Optional

from ...src.chat.message_receive.message import (
    GroupInfo,
    MessageInfo,
    SessionMessage,
    UserInfo,
)
from ...src.A_memorix.core.utils.summary_identity import MAX_NESTING_DEPTH
from ...src.common.data_models.message_component_data_model import (
    AtComponent,
    EmojiComponent,
    FileComponent,
    ForwardComponent,
    ForwardNodeComponent,
    ImageComponent,
    MessageSequence,
    ReplyComponent,
    StandardMessageComponents,
    TextComponent,
    VoiceComponent,
)
from .message_adapter import component_text


def _group_info(event: AstrMessageEvent) -> Optional[GroupInfo]:
    """群聊身份；私聊返回 `None`，与上游 `group_info is None` 的判据一致。

    群名取自 `message_obj.group.group_name`：宿主的 `AstrMessageEvent` 只有
    `get_group_id()`，没有 `get_group_name()`，群名挂在 `AstrBotMessage` 的
    `Group` 上（宿主 `agent_input.py` 也是这么取的）。
    """
    group_id = str(event.get_group_id() or "")
    if not group_id:
        return None
    group = event.message_obj.group
    return GroupInfo(
        group_id=group_id,
        group_name=str(group.group_name or "") if group else "",
    )


def message_components(
    components_in: List[object], depth: int = 0, *, allowed: Optional[Callable[[str], bool]] = None,
) -> List[StandardMessageComponents]:
    """宿主消息链 → 上游顶层组件。

    保留发送者的文本、@、引用和合并转发：摘要窗口要能区分「谁引用了谁的
    哪句话」，转发内容标明来源，不能算作当前作者的自述。媒体由各自的处理
    链解析，这里只留占位。保留真实 @ 的平台昵称，画像候选由
    `_resolve_candidate()` 排除机器人自身。
    """
    if depth > MAX_NESTING_DEPTH:
        return [TextComponent("[嵌套转发已截断]")]
    components: List[StandardMessageComponents] = []
    for component in components_in:
        if isinstance(component, Plain):
            components.append(TextComponent(component.text))
        elif isinstance(component, At):
            uid = str(component.qq or "")
            if uid and uid != "all" and (allowed is None or allowed(uid)):
                components.append(AtComponent(target_user_id=uid, target_user_nickname=component.name or None))
        elif isinstance(component, Reply):
            uid = str(component.sender_id or "")
            if uid and allowed is not None and not allowed(uid):
                continue
            content = component.message_str or "".join(component_text(part) for part in component.chain or [])
            components.append(ReplyComponent(
                target_message_id=str(component.id or ""),
                target_message_content=content or None,
                target_message_sender_id=uid,
                target_message_sender_nickname=component.sender_nickname or None,
            ))
        elif isinstance(component, (Node, Nodes)):
            nodes = component.nodes if isinstance(component, Nodes) else [component]
            forward = []
            for node in nodes:
                uid = str(node.uin or "") if node.uin != "0" else ""
                if allowed is not None and not allowed(uid):
                    continue
                forward.append(ForwardComponent(
                    user_nickname=node.name or "", user_id=uid or None, message_id=str(node.id or ""),
                    content=message_components(node.content, depth + 1, allowed=allowed) or [TextComponent("[空消息]")],
                ))
            if forward:
                components.append(ForwardNodeComponent(forward))
        elif isinstance(component, Forward):
            components.append(ForwardNodeComponent([
                ForwardComponent(user_nickname="", message_id=component.id, content=[TextComponent("[转发消息]")]),
            ]))
        elif isinstance(component, Image):
            components.append(ImageComponent(binary_hash="", content="[图片]"))
        elif isinstance(component, Face):
            components.append(EmojiComponent(binary_hash="", content=component_text(component)))
        elif isinstance(component, File):
            components.append(FileComponent(name=component.name))
        elif isinstance(component, Record):
            components.append(VoiceComponent(binary_hash="", content="[语音消息]"))
    return components


def to_session_message(event: AstrMessageEvent, entry: Optional[dict] = None) -> SessionMessage:
    """宿主事件 → 上游形状的 `SessionMessage`。

    正文由调用方在需要时另行填充：渲染走
    `astrbot_compat/event/message_adapter.py::compose_message_text()`，两者职责
    分开，本函数只负责身份与顶层组件。
    """
    # OneBot 会将群名片优先填入 get_sender_name()，真实昵称取原始发送者字段。
    raw = getattr(event.message_obj, "raw_message", None)
    sender = raw.get("sender") if isinstance(raw, dict) else None
    nickname = entry["sender"] if entry else str(event.get_sender_name() or "")
    cardname = None
    if not entry and isinstance(sender, dict):
        nickname = str(sender.get("nickname") or nickname)
        if "card" in sender:
            cardname = str(sender["card"] or "")
    account_id = str(event.get_self_id() or "").strip()
    is_notify = isinstance(raw, dict) and raw.get("post_type") == "notice"
    return SessionMessage(
        account_id=account_id,
        is_notify=is_notify,
        message_id=entry["message_id"] if entry else str(event.message_obj.message_id or ""),
        platform=str(event.get_platform_name() or ""),
        session_id=event.unified_msg_origin,
        bot_user_id=account_id,
        message_info=MessageInfo(
            user_info=UserInfo(
                user_id=entry["sender_id"] if entry else str(event.get_sender_id() or ""),
                user_nickname=nickname,
                user_cardname=cardname,
            ),
            group_info=_group_info(event),
        ),
        raw_message=MessageSequence(components=message_components(
            entry["components"] if entry else event.get_messages(),
        )),
    )


__all__ = ["message_components", "to_session_message"]
