"""图片存储路径的解析与序列化。

图片不再由插件复制副本：AstrBot 收到媒体后统一落在宿主的 `data/temp`
（`media_image_*`），这里只负责把库里记的文件名解析成那支缓存文件的绝对路径。

记录里存的是**文件名**（不含目录），因为宿主缓存目录由宿主决定，把绝对路径
写进库会和安装位置绑死。文件名本身已经由宿主带上时间戳与随机后缀，因此同一
hash 的图在库里只有一条记录、却可能在不同时刻指向不同的缓存文件——描述按 hash
缓存，原图始终以宿主那份为准。
"""

from pathlib import Path

from astrbot.core.utils.astrbot_path import get_astrbot_temp_path

from ..paths import get_instance_root


PROJECT_ROOT = get_instance_root()
# 宿主缓存目录：入站媒体与派生预览都落在这里，由宿主的 TempDirCleaner 按总量淘汰
HOST_MEDIA_ROOT = Path(get_astrbot_temp_path())


class StoredImagePathError(ValueError):
    """图片存储路径既不在插件目录内，也不在宿主缓存目录内。"""


def resolve_stored_image_path(stored_path: str | Path) -> Path:
    """把库里的记录解析成真实文件路径。

    兼容三种形态：宿主缓存目录里的文件名（当前写法）、相对插件根目录的路径
    （旧版本 `images/<hash>.jpeg`）、以及绝对路径。
    """
    if not str(stored_path).strip():
        raise StoredImagePathError("图片路径不能为空")
    path = Path(stored_path)
    if path.is_absolute():
        return path.resolve()
    plugin_relative = (PROJECT_ROOT / path).resolve()
    if plugin_relative.exists():
        return plugin_relative
    # 旧记录还指着插件内的 images/ 副本，新记录只有宿主缓存文件名
    return (HOST_MEDIA_ROOT / path.name).resolve()


def serialize_stored_image_path(file_path: str | Path) -> str:
    """把真实文件路径序列化成库里的存储值。

    宿主缓存目录内的文件只记文件名（安装位置无关）；插件目录内的旧副本记相对
    路径，便于老数据继续可读。
    """
    if not str(file_path).strip():
        raise StoredImagePathError("图片路径不能为空")
    resolved_path = Path(file_path).resolve()
    if resolved_path.parent == HOST_MEDIA_ROOT:
        return resolved_path.name
    try:
        return resolved_path.relative_to(PROJECT_ROOT).as_posix()
    except ValueError as exc:
        raise StoredImagePathError(
            f"图片路径既不在插件目录也不在宿主缓存目录内: {file_path}"
        ) from exc


def stored_image_paths_equal(left: str | Path, right: str | Path) -> bool:
    """按真实路径语义比较两个图片存储值。"""
    return resolve_stored_image_path(left) == resolve_stored_image_path(right)


__all__ = [
    "HOST_MEDIA_ROOT",
    "StoredImagePathError",
    "resolve_stored_image_path",
    "serialize_stored_image_path",
    "stored_image_paths_equal",
]
