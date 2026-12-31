"""合并转发消息的展开。

上游 `SessionMessage.process_forward_component()`
（`src/chat/message_receive/message.py`）把转发逐节点展开成：

```text
【合并转发消息:
【发送者】: 节点内容
【发送者】: 节点内容
】
```

节点之间按 `recursion_depth` 缩进，嵌套转发继续展开。这里对齐同一形态，
但落地方式不同：上游在组件转文本时同步展开，本插件在**入口阶段**把展开
结果原地写回消息链，之后 `astrbot_compat/event/message_adapter.compose_message_text()` 等同步函数就能直接看到
转发正文。

之所以要在入口做，是因为 `compose_message_text()` 是同步函数，被
`is_skipped_message()`、防抖窗口等多处调用；
把网络请求塞进去会让所有这些调用点都跟着变复杂。而 `Forward` 组件只带一个
`id`，内容必须联网拉取，无法在同步路径上完成。

两类转发要分开处理：

- `Node` / `Nodes`：节点内容已在内存的消息链里，直接递归展开，不需要网络。
- `Forward`：只有 `id`，需要 `get_forward_msg` 拉取。拉取失败时保留
  `[转发消息]` 占位，不让整条消息失败。
"""

from astrbot.api import logger
from astrbot.api.message_components import (
    At,
    AtAll,
    File,
    Forward,
    Image,
    Node,
    Nodes,
    Plain,
    Record,
)
from astrbot.core.utils.quoted_message.onebot_client import OneBotClient
from typing import List, Tuple

MAX_FORWARD_DEPTH = 3
"""嵌套转发的最大展开层数。

上游用 `recursion_depth` 隐式限制（转文本本身有深度），这里给显式上限：
转发可以套转发，恶意或异常数据会造成无限递归。
"""

FORWARD_CONTEXT = "[转发消息]"
"""取不到转发内容时的占位，与 `utils/context.py` 的组件占位一致。"""


def _node_sender_name(node) -> str:
    """节点的发送者名，与上游 `usr_info.cardname or nickname or user_id` 同序。"""
    name = node.name or node.uin or ""
    return str(name).strip() or "未知用户"


def _node_marker(level: int) -> str:
    """节点行的横线前缀，与上游 `recursion_depth` 的实际取值对齐。

    上游 `process_single_component()` 调 `process_forward_component()` 时传
    `recursion_depth + 1`（顶层由此从 1 起算），后者再把
    `recursion_depth + 1` 传给 `_process_multiple_components()` 处理节点内容，
    因此每嵌套一层 `recursion_depth` 加 2，行前缀是
    `'-' * recursion_depth * 2`：顶层 2 个横线、第二层 6 个、第三层 10 个。
    """
    return "-" * (2 + 4 * max(0, level))


def _join_node_lines(node_texts: list[tuple[str, str]], depth: int) -> str:
    """把节点内容拼成上游的【合并转发消息】形态。

    上游 `process_forward_component()` 的构造是
    `"【合并转发消息: \n" + "\n".join(行) + "\n】"`，行为
    `f"{'-' * recursion_depth * 2} 【{发送者}】: {内容}"`——嵌套越深横线越长。
    """
    marker = _node_marker(depth)
    lines = [
        f"{marker} 【{sender}】: {text}" for sender, text in node_texts if text
    ]
    if not lines:
        return FORWARD_CONTEXT
    return "【合并转发消息: \n" + "\n".join(lines) + "\n】"


def _component_to_text(component, depth: int) -> str:
    """把节点内的一个组件转成文本，供转发内容使用。

    这里不复用 `astr/event/message_adapter.component_text()`：那个函数是同步的消息正文
    提取口径；转发内容需要递归展开嵌套的 `Node`/`Nodes`，展开逻辑在本模块。
    两边对普通组件（文本、图片、语音等）的占位必须保持一致。
    """
    if isinstance(component, Plain):
        return component.text or ""
    if isinstance(component, AtAll):
        return "@all"
    if isinstance(component, At):
        name = component.name or component.qq or ""
        return f"@{name}" if name else ""
    if isinstance(component, Image):
        return "[图片]"
    if isinstance(component, Record):
        return "[语音消息]"
    if isinstance(component, File):
        return f"[文件] {component.name}" if component.name else "[文件]"
    if isinstance(component, (Node, Nodes)):
        return _expand_nodes_text(component, depth + 1)
    if isinstance(component, Forward):
        # 嵌套的 Forward 只带 id，这里不再级联请求：一次展开里发多个网络
        # 请求会拖长入口延迟，且深度不可控。留占位由外层决定是否再展开。
        return FORWARD_CONTEXT
    text = getattr(component, "text", None)
    return str(text) if text else ""


def _expand_nodes_text(component, depth: int = 0) -> str:
    """把 `Node` / `Nodes` 展开成文本。"""
    if depth > MAX_FORWARD_DEPTH:
        return FORWARD_CONTEXT

    nodes = component.nodes if isinstance(component, Nodes) else [component]
    entries: list[tuple[str, str]] = []
    for node in nodes:
        inner = " ".join(
            _component_to_text(item, depth) for item in (node.content or [])
        ).strip()
        entries.append((_node_sender_name(node), inner))
    return _join_node_lines(entries, depth)


def _parse_forward_payload(payload: dict, depth: int = 0) -> List[Node]:
    """把 `get_forward_msg` 的返回解析成可逐层浏览的转发节点。

    协议字段各平台不一（OneBot11 用 `messages`，部分实现用 `message` /
    `nodes` / `nodeList`），因此逐个尝试。节点内的 `content` 可能是组件
    列表、也可能是原始 JSON 字符串。
    """
    if not isinstance(payload, dict):
        return []
    data = payload.get("data") if isinstance(payload.get("data"), dict) else payload
    nodes = (
        data.get("messages")
        or data.get("message")
        or data.get("nodes")
        or data.get("nodeList")
    )
    if not isinstance(nodes, list):
        return []

    parsed: List[Node] = []
    for node in nodes:
        if not isinstance(node, dict):
            continue
        if node.get("type") == "node" and isinstance(node.get("data"), dict):
            node = node["data"]
        sender = node.get("sender")
        if not isinstance(sender, dict):
            sender = {}
        sender_name = (
            sender.get("card")
            or sender.get("nickname")
            or sender.get("user_id")
            or node.get("name")
            or node.get("nickname")
            or node.get("uin")
            or "未知用户"
        )
        content = node.get("content") or node.get("message") or []
        parts = []
        if isinstance(content, str) and content.strip():
            parts.append(Plain(content.strip()))
        elif isinstance(content, list):
            for segment in content:
                if not isinstance(segment, dict):
                    continue
                if segment.get("type") in ("forward", "nodes"):
                    nested = segment.get("data") or {}
                    if nested.get("id"):
                        parts.append(Forward(id=str(nested["id"])))
                        continue
                    if depth < MAX_FORWARD_DEPTH:
                        children = _parse_forward_payload(nested, depth + 1)
                        if children:
                            parts.append(Nodes(nodes=children))
                            continue
                if text := _segment_to_text(segment):
                    parts.append(Plain(text))
        parsed.append(Node(
            name=str(sender_name), uin=str(sender.get("user_id") or node.get("uin") or ""), content=parts,
        ))
    return parsed


def _segment_to_text(segment) -> str:
    """把 onebot 字典段转成文本占位。"""
    if not isinstance(segment, dict):
        return ""
    seg_type = segment.get("type")
    data = segment.get("data") if isinstance(segment.get("data"), dict) else {}
    if seg_type in ("text", "plain"):
        return str(data.get("text") or "")
    if seg_type == "image":
        return "[图片]"
    if seg_type == "record":
        return "[语音消息]"
    if seg_type == "video":
        return "[视频]"
    if seg_type == "face":
        return "[表情包]"
    if seg_type == "at":
        target = data.get("name") or data.get("qq") or ""
        return f"@{target}" if target else ""
    if seg_type == "file":
        name = data.get("name") or data.get("file") or ""
        return f"[文件] {name}" if name else "[文件]"
    if seg_type in ("forward", "nodes"):
        return FORWARD_CONTEXT
    if seg_type == "json":
        return "[json]"
    return ""


async def _fetch_forward_nodes(client: OneBotClient, forward_id: str) -> List[Node]:
    """拉取一条转发的节点内容，失败返回空列表。"""
    try:
        payload = await client.get_forward_msg(forward_id)
    except Exception as exc:
        logger.warning(f"[MaiBot] 拉取转发消息失败: {exc}")
        return []
    return _parse_forward_payload(payload or {})


async def expand_forward_components(event) -> bool:
    """展开消息链里的合并转发，把正文写回消息链与消息字符串。

    返回是否发生了展开。展开是把转发组件替换成等价的 `Plain` 组件，因此
    后续所有路径（`compose_message_text()`、`is_skipped_message()`、
    图片识别）都能看到转发正文，不需要各自再处理一次。

    `event.message_str` 一并更新：`get_message_str()` 直接返回它，
    `on_feature_message` 用它判断空消息，不更新的话纯转发消息会被当成空消息
    丢掉。
    """
    chain = event.get_messages()
    if not chain:
        return False

    # 只有确实含转发组件时才去解析：绝大多数消息没有转发，不该有额外开销。
    if not any(isinstance(item, (Node, Nodes, Forward)) for item in chain):
        return False

    client = OneBotClient(event)
    roots = []
    source_chain = []
    new_chain: list = []
    for component in chain:
        if isinstance(component, Forward) and component.id:
            nodes = await _fetch_forward_nodes(client, component.id)
            if nodes:
                component = Nodes(nodes=nodes)
        source_chain.append(component)
        if isinstance(component, (Node, Nodes, Forward)):
            roots.append(component)
            text = FORWARD_CONTEXT if isinstance(component, Forward) else _expand_nodes_text(component)
            new_chain.append(Plain(text=text))
        else:
            new_chain.append(component)

    # 正文供入口过滤与历史使用，节点树只在本批次按 msg_id 展开。
    event.set_extra("maibot_forward_roots", roots)
    event.set_extra("maibot_source_chain", source_chain)
    chain[:] = new_chain

    # 同步 `message_str`：转发原始串通常只是占位，与展开结果拼接后才能正确
    # 参与空消息判定与学习素材收集。
    joined = "".join(
        item.text if isinstance(item, Plain) else ""
        for item in chain
        if isinstance(item, Plain)
    ).strip()
    if joined:
        try:
            event.message_str = joined
        except Exception as exc:
            logger.warning(f"[MaiBot] 回写转发文本失败: {exc}")
    return True


# ========== 按 msg_id 逐层浏览（view_forward_message 工具） ==========


def _inline(text: str) -> str:
    """把多行文本压成单行，与上游 `_normalize_inline_text` 一致。"""
    return " ".join((text or "").split()).strip()


def _nodes_of(component) -> list:
    """取出转发组件里的节点列表。"""
    if isinstance(component, Nodes):
        return list(component.nodes or [])
    if isinstance(component, Node):
        return [component]
    return []


def _browser_lines(component, path: tuple[int, ...]) -> str:
    """构造某一层转发的正文，嵌套转发留出下一次展开的 path。

    输出与上游 `_build_forward_full_text` 同构：每行 `【发送者】: 内容`，
    整体包在 `【合并转发消息:` 与 `】` 之间。
    """
    lines = ["【合并转发消息:"]
    nested_index = 0
    for node in _nodes_of(component):
        sender = _node_sender_name(node)
        parts: list[str] = []
        for item in node.content or []:
            if isinstance(item, (Node, Nodes, Forward)):
                parts.append(
                    f"[嵌套转发消息，path={[*path, nested_index]}，"
                    "可再次调用 view_forward_message 展开]"
                )
                nested_index += 1
                continue
            if text := _inline(_component_to_text(item, 0)):
                parts.append(text)
        lines.append(f"【{sender}】: {' '.join(parts).strip() or '[空消息]'}")
    lines.append("】")
    return "\n".join(lines)


async def forward_content_of(event, roots: List, path: List[int]) -> str:
    """按 path 逐级定位嵌套转发，只有浏览对应层时才请求仅带 id 的节点。"""
    targets: List[Tuple[int, ...]] = [tuple(path)] if path else [(index,) for index in range(len(roots))]
    lines = []
    for target_path in targets:
        current = roots
        for depth, index in enumerate(target_path):
            if index >= len(current):
                raise ValueError(f"转发消息路径无效：第 {depth + 1} 级索引 {index} 超出范围。")
            target = current[index]
            if isinstance(target, Forward):
                nodes = await _fetch_forward_nodes(OneBotClient(event), target.id)
                if not nodes:
                    raise ValueError(f"未能拉取转发内容，path={list(target_path[:depth + 1])}。")
                target = Nodes(nodes=nodes)
            if depth + 1 < len(target_path):
                current = [
                    item for node in _nodes_of(target) for item in node.content
                    if isinstance(item, (Node, Nodes, Forward))
                ]
        lines.append(_browser_lines(target, target_path))
    return "\n".join(lines)
