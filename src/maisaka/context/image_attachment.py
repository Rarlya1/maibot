"""从运行上下文解析图片，供内置回复和插件能力共用。"""

from dataclasses import dataclass
from typing import TYPE_CHECKING
import asyncio
import hashlib

from ...chat.image_system.image_manager import ImageManager
from ...common.utils.image_path import resolve_stored_image_path
from .message_id_alias import to_display_message_id

if TYPE_CHECKING:
    from ....astrbot_compat.core.planner_tools import PlannerTurn


@dataclass(frozen=True)
class ContextImage:
    """当前消息和工具保留宿主图片引用，历史消息只持有原图哈希。"""

    reference: str = ""
    binary_hash: str = ""

    async def load(self) -> str:
        if self.reference:
            return self.reference
        if not self.binary_hash:
            raise ValueError("目标图片数据不可读取。")
        record = await asyncio.to_thread(ImageManager._get_image_record, self.binary_hash)
        if record is None:
            raise ValueError("历史图片记录已过期。")
        path = resolve_stored_image_path(record.full_path)
        if not path.is_file() or hashlib.sha256(await asyncio.to_thread(path.read_bytes)).hexdigest() != self.binary_hash:
            raise ValueError("历史图片已过期或内容不匹配。")
        return str(path)


async def resolve_context_image(
    runtime: "PlannerTurn", source_id: str, image_index: int = 0,
) -> str:
    """按当前上下文消息编号或工具媒体索引读取图片，保留原始图片序号。"""

    if not isinstance(source_id, str) or not source_id.strip():
        raise ValueError("图片附件需要提供 msg_id 或 media_index。")
    if type(image_index) is not int or image_index < 0:
        raise ValueError("图片序号必须是非负整数。")
    source_id = source_id.strip()
    # SDK 调用同样接受模型可见的短编号；工具媒体索引仍使用原始值。
    source_id = runtime.message_id_aliases.get(source_id, source_id)
    reference = (f"media_index={source_id}" if source_id.startswith("tool_result:")
                 else f"msg_id={to_display_message_id(source_id)}")

    if source_id.startswith("tool_result:"):
        if source_id not in runtime.tool_media:
            raise ValueError(f"没有找到工具媒体：{reference}。请使用上下文实际提供的图片索引；文本或 SVG 源码不是图片附件。")
        images = [ContextImage(reference=runtime.tool_media[source_id])]
    else:
        if source_id not in runtime.batch_images:
            raise ValueError(f"没有找到消息：{reference}")
        images = runtime.batch_images[source_id]

    # 保留原始图片序号；不能过滤加载失败的图片，否则会发送另一张图。
    if image_index >= len(images):
        raise ValueError(f"图片序号超出范围：index={image_index}，该消息共有 {len(images)} 张图片。")
    image = images[image_index]
    if not image.reference and not image.binary_hash:
        raise ValueError(f"目标图片数据不可读取：{reference}，index={image_index}")
    return await image.load()
