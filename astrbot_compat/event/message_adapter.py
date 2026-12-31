"""AstrBot 消息组件到可见文本的适配。

上游 `src/maisaka/context/message_adapter.py` 处理的是 MaiBot 自己的
`MessageSequence`，函数集合是说话人前缀的格式化与解析；插件这里处理 AstrBot
的组件对象，函数集合是组件渲染与图片引用提取，两者**不是一一对应**，只是
同一层的同等位置。消息链渲染必须留在 `astr/`，`maisaka/` 只接收渲染好的正文。
详见 `docs/maisaka-parity.md`。
"""

from astrbot.api.message_components import Image
from astrbot.core.message.components import ComponentType
from typing import Any, Dict, List, Optional

FACE_PLACEHOLDER = "[表情包]"
"""表情段的占位前缀，与上游 `process_emoji_component()` 的 `[表情包: 描述]` 同形。"""


def raw_face_payloads(event) -> List[Dict[str, Any]]:
    """OneBot 保留 face 组件但会跳过 mface。未转成组件的表情单独放在末尾。"""
    raw = getattr(getattr(event, "message_obj", None), "raw_message", None)
    if not isinstance(raw, dict) or not isinstance(raw.get("message"), list):
        return []
    segments = [segment for segment in raw["message"] if isinstance(segment, dict)
                and segment.get("type") in ("face", "mface") and isinstance(segment.get("data"), dict)]
    if len(segments) > sum(getattr(component, "type", None) == ComponentType.Face for component in event.get_messages()):
        segments.sort(key=lambda segment: segment["type"] == "mface")
    return [segment["data"] for segment in segments]


def face_text(component, raw_face: Optional[Dict[str, Any]] = None) -> str:
    """优先采用可读名称，只有目录编号时也区分不同表情。"""
    data = raw_face or {}
    for label in (getattr(component, "summary", ""), getattr(component, "name", ""),
                  data.get("summary"), data.get("name")):
        if label and str(label).strip():
            return f"[表情包: {str(label).strip()}]"
    face_id = getattr(component, "id", data.get("id"))
    return FACE_PLACEHOLDER if face_id in (None, "") else f"[表情包: 表情{face_id}]"


def component_text(component, self_id: str = "", raw_face: Optional[Dict[str, Any]] = None) -> str:
    """Render one AstrBot component as its visible text fragment."""
    component_type = getattr(component, "type", None)
    if component_type == ComponentType.Reply:
        return ""
    if component_type == ComponentType.Plain:
        return getattr(component, "text", "") or ""
    if component_type == ComponentType.At:
        name = getattr(component, "name", "") or getattr(component, "qq", "")
        return f"@{name}" if name else ""
    if component_type == ComponentType.Face:
        return face_text(component, raw_face)
    if component_type == ComponentType.Record:
        return "[语音消息]"
    if component_type == ComponentType.Video:
        return "[视频]"
    if component_type == ComponentType.File:
        name = getattr(component, "name", "") or ""
        return f"[文件] {name}".strip() if name else "[文件]"
    if component_type in (ComponentType.Node, ComponentType.Nodes):
        return "[转发消息]"
    if component_type == ComponentType.Json:
        data = getattr(component, "data", None)
        if isinstance(data, dict):
            text = data.get("text") or data.get("prompt") or ""
            if text:
                return str(text)
        return "[json]"
    if component_type == ComponentType.Share:
        title = getattr(component, "title", "") or ""
        return f"[分享] {title}".strip() if title else "[分享]"
    if component_type == ComponentType.Music:
        title = getattr(component, "title", "") or ""
        return f"[音乐] {title}".strip() if title else "[音乐]"
    if component_type == ComponentType.Location:
        title = getattr(component, "title", "") or ""
        return f"[位置] {title}".strip() if title else "[位置]"
    if component_type == ComponentType.Contact:
        return "[名片]"
    if component_type == ComponentType.Poke:
        # 戳一戳要带上「戳谁」。宿主适配器把通知事件里的 `target_id` 写进
        # `Poke(id=...)`（aiocqhttp_platform_adapter 的 notice 分支），只渲染
        # 成「[戳一戳]」会把对象整条丢掉，模型看不出戳的是自己还是别人。
        # 戳到自己写成「你」，与 @ 自己的处理同口径；其余给 QQ 号——渲染层
        # 拿不到成员昵称，编号比猜一个名字可靠。
        target = component.target_id() if hasattr(component, "target_id") else None
        if not target:
            return "[戳一戳]"
        if self_id and str(target) == str(self_id):
            return "[戳一戳 你]"
        return f"[戳一戳 {target}]"
    if component_type == ComponentType.Forward:
        return "[转发消息]"
    return str(getattr(component, "text", None) or getattr(component, "name", None) or "")


def is_image_component(component) -> bool:
    """Recognize image components across AstrBot component construction styles."""
    return isinstance(component, Image) or getattr(component, "type", None) == ComponentType.Image


def has_image_components(event) -> bool:
    """判断当前消息是否包含图片组件。"""
    return any(is_image_component(component) for component in event.get_messages())


def image_refs_of(components) -> list[str]:
    """Return component-provided image references without resolving or loading them."""
    refs: list[str] = []
    for component in components or []:
        if not is_image_component(component):
            continue
        ref = getattr(component, "url", "") or getattr(component, "file", "")
        if ref:
            refs.append(ref)
    return refs


def compose_message_text(
    event, image_placeholder: str = "", face_texts: Optional[List[str]] = None,
    image_texts: Optional[Dict[int, str]] = None,
) -> str:
    """Render a message chain, optionally placing a marker at each image position.

    `face_texts` 按表情段出现顺序覆盖默认渲染，供已取到表情描述的调用方复用
    同一遍渲染，不另拼一份正文。
    """
    # self_id 用于把「戳到自己」渲染成「你」，与 `_message_components()` 里
    # 拿 `event.get_self_id()` 挡掉 @ 自己同一口径。
    self_id = str(event.get_self_id() or "")
    raw_faces = raw_face_payloads(event)
    face_index = 0
    image_index = 0
    parts = []
    for component in event.get_messages():
        if image_placeholder and is_image_component(component):
            parts.append(image_texts.get(image_index, image_placeholder) if image_texts else image_placeholder)
            image_index += 1
            continue
        if getattr(component, "type", None) == ComponentType.Face:
            raw_face = raw_faces[face_index] if face_index < len(raw_faces) else None
            override = face_texts[face_index] if face_texts and face_index < len(face_texts) else ""
            face_index += 1
            parts.append(override or component_text(component, self_id, raw_face))
            continue
        parts.append(component_text(component, self_id))
    for index in range(face_index, len(raw_faces)):
        parts.append(face_texts[index] if face_texts else face_text(None, raw_faces[index]))
    text = "".join(parts).strip()
    return text or event.get_message_str().strip()
