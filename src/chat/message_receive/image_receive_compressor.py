"""处理已由 AstrBot 展开转发、取得图片字节的入站消息。"""

from dataclasses import dataclass
from pathlib import Path
from typing import List, Literal
import hashlib

from ...common.logger import get_logger
from ...common.utils.utils_image import ImageUtils

logger = get_logger("image_receive_compressor")

OversizedImageHandleMethod = Literal["compress", "discard"]


@dataclass
class ImageReceiveProcessReport:
    compressed_count: int = 0
    discarded_count: int = 0
    original_bytes: int = 0
    compressed_bytes: int = 0
    discarded_bytes: int = 0


@dataclass
class ReceivedImage:
    """保留宿主组件和素材位置，压缩时只更新待识别的字节与哈希。"""

    component: object
    path: Path
    binary_data: bytes
    binary_hash: str
    index: int


def process_received_images_in_message(components: List[ReceivedImage]) -> ImageReceiveProcessReport:
    """按视觉配置处理入站消息中的过大图片组件。"""
    from ...config.config import global_config

    visual_config = global_config.visual
    if not visual_config.handle_oversized_images:
        return ImageReceiveProcessReport()

    max_image_size_bytes = int(float(visual_config.max_image_size_mb) * 1024 * 1024)
    if max_image_size_bytes <= 0:
        return ImageReceiveProcessReport()

    report = ImageReceiveProcessReport()
    retained_components: List[ReceivedImage] = []
    for component in components:
        if _process_image_component(component, max_image_size_bytes, visual_config.oversized_image_handle_method, report):
            retained_components.append(component)
    components[:] = retained_components
    return report


def _process_image_component(
    component: ReceivedImage,
    max_image_size_bytes: int,
    handle_method: OversizedImageHandleMethod,
    report: ImageReceiveProcessReport,
) -> bool:
    image_bytes = component.binary_data
    if not image_bytes or len(image_bytes) <= max_image_size_bytes:
        return True

    component_name = "图片"
    if handle_method == "discard":
        report.discarded_count += 1
        report.discarded_bytes += len(image_bytes)
        logger.info(f"接收{component_name}过大，已丢弃: {len(image_bytes) / 1024:.1f}KB, image_hash={component.binary_hash}")
        return False

    if handle_method == "compress":
        _compress_image_component(component, image_bytes, max_image_size_bytes, report, component_name)
        return True

    raise ValueError(f"未知的过大图片处理方法: {handle_method}")


def _compress_image_component(
    component: ReceivedImage,
    image_bytes: bytes,
    max_image_size_bytes: int,
    report: ImageReceiveProcessReport,
    component_name: str,
) -> None:
    try:
        compressed_bytes = ImageUtils.compress_image_to_size(image_bytes, max_image_size_bytes)
    except Exception as exc:
        logger.warning(f"接收{component_name}压缩失败，保持原图: {exc}")
        return
    if len(compressed_bytes) >= len(image_bytes):
        return

    component.binary_data = compressed_bytes
    component.binary_hash = hashlib.sha256(compressed_bytes).hexdigest()
    report.compressed_count += 1
    report.original_bytes += len(image_bytes)
    report.compressed_bytes += len(compressed_bytes)
    logger.info(
        f"接收{component_name}已压缩: "
        f"{len(image_bytes) / 1024:.1f}KB -> {len(compressed_bytes) / 1024:.1f}KB, "
        f"image_hash={component.binary_hash}"
    )
