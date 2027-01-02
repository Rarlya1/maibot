"""消息入口的图片与表情识别：把消息里的图片换成交给模型的文字描述。

对齐上游 `src/chat/message_receive/message.py::process_image_component()` 与
`process_emoji_component()`：上游由 `SessionMessage` 逐组件调
`image_manager.get_image_description()` / `emoji_manager.get_emoji_description()`，
把结果写回 `component.content`。插件的消息由 AstrBot 的 `AstrMessageEvent` 承载，
组件是 `Image` 和只带 `id` 的 `Face`，因此这里读出字节与哈希、按
`visual.max_image_size_mb` / `visual.oversized_image_handle_method` 处理过大图片
（接收侧压缩由 `image_receive_compressor` 负责），再分别交给 `ImageManager` /
`EmojiManager` 拿描述，最后拼成 `<image_content>` 块与 `[表情包: 描述]` 装饰正文。

表情段分两种：平台表情（`face`）只有目录 ID，`mface` 之类的真实表情图带地址。
前者按平台名称、原始事件描述、`表情<id>` 的顺序渲染成纯文本，不进图片表、也不
当作内容哈希；后者与图片一样取字节，但走表情库，描述写成 `[表情包: 描述]`。

未配置视觉 provider 时仍会把图片登记进 `images` 表、把表情登记进 `emojis` 表，
只跳过模型调用：上游 `get_image_description()` 也是先 `ensure_image_saved()` 再判断
`_is_vlm_task_configured()`，图片因此落进缓存，等配置好视觉模型后可以直接
补算描述。正文此时只保留 `[图片]` 占位，接收侧处理后的图片放行给后续流程。
"""

from __future__ import annotations

from astrbot.api.message_components import Image
from astrbot.core.message.components import ComponentType
from itertools import zip_longest
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import asyncio
import hashlib

from .message_adapter import (
    compose_message_text,
    face_text,
    is_image_component,
    raw_face_payloads,
)
from ...src.common.async_work import run_sync_work
from ...src.common.logger import get_logger
from ...src.chat.message_receive.image_receive_compressor import ReceivedImage, process_received_images_in_message

logger = get_logger("image_processor")

# 默认识图等待秒数，与上游 `visual.wait_image_recognize_max_time` 一致
DEFAULT_WAIT_TIMEOUT = 32.0


async def process_image_message(
    event,
    context,
    config: dict | None = None,
) -> Tuple[str, List[object]]:
    """返回带图片与表情描述的正文和仍需交给宿主的图片组件。

    整条消息的图片全部识别：张数上限由组装请求时的限制负责，入口不做截断
    （见模块 docstring）。识别受 `image_wait_timeout` 约束——超时后已拿到
    的描述照常使用，未完成的保持 `[图片]` 占位并放行接收侧处理后的图片。

    原始消息链仍供 `attach_pic` 按序号取图。回复和历史补写只使用第二个返回值，
    已有描述的图片与按 `discard` 丢弃的图片都不再随请求发送。表情段不进这个
    返回值：真实表情图只用于文本描述，不会被当作普通图片交给宿主。
    """
    config = config or {}
    timeout = float(config.get("image_wait_timeout", DEFAULT_WAIT_TIMEOUT))
    emoji_manager = config.get("emoji_manager")
    face_texts = await process_face_message(event, emoji_manager, timeout)
    manager = config.get("image_manager")
    if manager is None:
        return compose_message_text(event, "[图片]", face_texts), [
            component for component in event.get_messages() if is_image_component(component)
        ]

    pending = await _collect_images(event)
    event.set_extra("maibot_image_hashes", [item.binary_hash if item else "" for item in pending])
    # 同一条消息里的重复图片按哈希去重：上游逐条 await，第二张会命中
    # 缓存；这里并发派发，不去重就会对同一张图并发识别、重复插记录。
    payloads: Dict[str, ReceivedImage] = {
        image.binary_hash: image for image in pending if image is not None
    }
    # 普通 Image 只有在表情库中已有语义标签时才作为表情，不能仅凭缓存记录判断。
    stickers: Dict[str, str] = {}
    if emoji_manager is not None:
        for digest in list(payloads):
            result = await emoji_manager.get_emoji_description(emoji_hash=digest, wait_for_build=False)
            if result:
                del payloads[digest]
                stickers[digest] = f"[表情包: {result[0]}]"
    image_texts = {
        index: stickers[image.binary_hash]
        for index, image in enumerate(pending) if image is not None and image.binary_hash in stickers
    }
    text = compose_message_text(event, "[图片]", face_texts, image_texts)
    if not payloads:
        return text, []

    # 上游 `wait_image_recognize_max_time=0` 表示「不等待」：只调度后台
    # 构建并立刻返回空占位。传 `timeout=None` 会变成无限等待，方向相反。
    results = await asyncio.gather(*(
        manager.get_image_description(image_bytes=image.binary_data, source_path=image.path, wait_for_build=False)
        for image in payloads.values()
    ), return_exceptions=True)
    if timeout > 0:
        waiting = [index for index, result in enumerate(results) if result == ""]
        digests = list(payloads)
        completed = await asyncio.gather(*(
            asyncio.wait_for(asyncio.shield(manager.await_description(digests[index])), timeout)
            for index in waiting
        ), return_exceptions=True)
        for index, result in zip(waiting, completed, strict=True):
            results[index] = result
    descriptions: Dict[str, str] = {}
    for digest, result in zip(payloads, results, strict=True):
        if isinstance(result, asyncio.TimeoutError):
            logger.warning(f"[MaiBot] 图片识别超时（{timeout:g}s），按占位继续")
        elif isinstance(result, BaseException):
            logger.warning(f"[MaiBot] 图片描述失败: {result}")
        elif result:
            descriptions[digest] = result

    content_parts = [text]
    unrecognized_images: List[object] = []
    for image in pending:
        if image is None or image.binary_hash in stickers:
            continue
        if description := descriptions.get(image.binary_hash):
            content_parts.append(f"<image_content>{description}</image_content>")
        else:
            unrecognized_images.append(image.component)
    return "\n".join(content_parts), unrecognized_images


async def process_face_message(event, emoji_manager, timeout: float = DEFAULT_WAIT_TIMEOUT) -> List[str]:
    """按表情段顺序返回渲染文本，真实表情图换成 `[表情包: 描述]`。

    默认文本来自平台名称、原始事件描述或 `表情<id>`，只在拿到表情库描述时替换。
    表情库缺失、取图失败或识别超时都保留默认文本，不让整条消息失败。
    """
    raw_faces = raw_face_payloads(event)
    faces = [item for item in event.get_messages() if getattr(item, "type", None) == ComponentType.Face]
    texts = []
    payloads: Dict[str, bytes] = {}
    slots: List[Tuple[int, str]] = []
    for position, (component, raw_face) in enumerate(zip_longest(faces, raw_faces)):
        texts.append(face_text(component, raw_face))
        if emoji_manager is None:
            continue
        ref = str(getattr(component, "url", "") or (raw_face or {}).get("url") or "").strip()
        if not ref.startswith(("https://", "http://")):
            # 平台表情只有目录 ID，没有图可识别，也不该按 ID 当哈希复用描述。
            continue
        try:
            path = Path(await Image.fromURL(ref).convert_to_file_path())
            payload = await asyncio.to_thread(path.read_bytes)
        except Exception as exc:
            logger.warning(f"[MaiBot] 读取表情图片失败: {exc}")
            continue
        if not payload:
            continue
        digest = hashlib.sha256(payload).hexdigest()
        payloads.setdefault(digest, payload)
        slots.append((position, digest))
    if not payloads:
        return texts

    results = await asyncio.gather(*(
        emoji_manager.get_emoji_description(emoji_bytes=payload, wait_for_build=False)
        for payload in payloads.values()
    ), return_exceptions=True)
    descriptions: Dict[str, str] = {}
    for digest, result in zip(payloads, results, strict=True):
        if isinstance(result, BaseException):
            logger.warning(f"[MaiBot] 表情包描述失败: {result}")
        elif result:
            descriptions[digest] = result[0]
    waiting = [digest for digest in payloads if digest not in descriptions]
    if timeout > 0 and waiting:
        completed = await asyncio.gather(*(
            asyncio.wait_for(asyncio.shield(emoji_manager.await_description(digest)), timeout)
            for digest in waiting
        ), return_exceptions=True)
        for digest, result in zip(waiting, completed, strict=True):
            if isinstance(result, asyncio.TimeoutError):
                logger.warning(f"[MaiBot] 表情包识别超时（{timeout:g}s），按占位继续")
            elif isinstance(result, BaseException):
                logger.warning(f"[MaiBot] 表情包描述失败: {result}")
            elif result:
                descriptions[digest] = result[0]
    for position, digest in slots:
        if description := descriptions.get(digest):
            texts[position] = f"[表情包: {description}]"
    return texts


async def _collect_images(event) -> List[Optional[ReceivedImage]]:
    """把消息链里的图片落成字节与哈希，被丢弃的返回 None 占位。

    压缩后的字节与哈希一并替换，描述因此存的是模型真正看到的那张图。
    只更换待识别的组件，不改写宿主原始消息链和 `attach_pic` 的引用顺序。
    """
    images: List[ReceivedImage] = []
    for component in event.get_messages():
        if not is_image_component(component):
            continue
        path = Path(await component.convert_to_file_path())
        payload = await asyncio.to_thread(path.read_bytes)
        images.append(ReceivedImage(component, path, payload, hashlib.sha256(payload).hexdigest(), len(images)))
    if not images:
        return []

    original_hashes = [image.binary_hash for image in images]
    collected: List[Optional[ReceivedImage]] = [None] * len(images)
    await run_sync_work(process_received_images_in_message, images)
    for image in images:
        if image.binary_hash != original_hashes[image.index]:
            # 由宿主媒体解析器分配独立缓存文件，同名来源和并发请求不互相覆盖。
            image.path = Path(await Image.fromBytes(image.binary_data).convert_to_file_path())
            image.component = Image.fromFileSystem(image.path)
        collected[image.index] = image
    return collected
