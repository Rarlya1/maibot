"""图片组件字节的读取与动图静帧化。

上游的消息组件自带 `binary_data` 与 `binary_hash`，入库前不必读盘；宿主的
`Image` 组件只有路径，所以「取字节」这一步要落在兼容层。

字节格式上有一处必须转换：图片记忆的 `asset_store` 只收静态
JPEG / PNG / WEBP / BMP，GIF 等动图会直接抛「不支持的图片格式」。AstrBot 已经
实现了动图处理——`prepare_model_image()` 会把多帧动图均匀抽取关键帧、拼成
3x3 静帧拼图并编码成 JPEG——这里直接复用它，插件不再自造一份拆帧逻辑。

静态图一律原样返回：`asset_store` 按**原始字节**的 SHA-256 存资产，重新编码会
让已入库图片的哈希对不上，同图召回随之失效。
"""

import io
from pathlib import Path

import asyncio

from astrbot.api import logger
from astrbot.core.utils.astrbot_path import get_astrbot_temp_path
from astrbot.core.utils.media_utils import (
    IMAGE_COMPRESS_DEFAULT_MAX_SIZE,
    prepare_model_image,
)

# `asset_store` 直接接受的静态格式；不在其中的（GIF 等）交给宿主拆帧
STILL_FORMATS = frozenset({"JPEG", "PNG", "WEBP", "BMP"})


def image_format_of(payload: bytes) -> str:
    """探测图片字节的实际格式，返回大写格式名（如 `GIF`、`PNG`）。

    扩展名不可信（表情文件常存成 `.gif` 却是静态图，反之亦然），按内容判定。
    """
    from PIL import Image as PILImage

    with PILImage.open(io.BytesIO(payload)) as image:
        return str(image.format or "").upper()


async def read_image_bytes(component) -> bytes:
    """读出图片组件的字节；动图转成静帧拼图后再返回。

    `convert_to_file_path()` 会把远程图片落到本地临时文件，因此读到的就是宿主
    拿到的原图字节。
    """
    source = Path(await component.convert_to_file_path())
    payload = source.read_bytes()

    if await asyncio.to_thread(image_format_of, payload) in STILL_FORMATS:
        return payload

    prepared = await prepare_model_image(
        str(source),
        max_size=IMAGE_COMPRESS_DEFAULT_MAX_SIZE,
        output_dir=Path(get_astrbot_temp_path()),
    )
    if prepared is None:
        return payload
    path, _is_montage, needs_cleanup, _original = prepared
    if not needs_cleanup:
        return payload
    try:
        converted = Path(path).read_bytes()
        logger.info(
            f"[MaiBot] 动图已转静帧拼图: {len(payload)} -> {len(converted)} 字节"
        )
        return converted
    finally:
        Path(path).unlink(missing_ok=True)


__all__ = ["image_format_of", "read_image_bytes"]
