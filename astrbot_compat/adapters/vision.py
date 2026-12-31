"""视觉模型调用的宿主适配。

上游 `src/services/llm_service.py` 的 `LLMServiceClient` 从模型配置里挑 VLM
任务并直连模型服务。AstrBot 已有按 provider 取模型的能力，插件不再建一套
客户端：这里只把「给一张图片要一段描述」翻译成宿主的
`prepare_request_images()` + `provider.text_chat()`。

`image_system/` 因此不 import astrbot，只依赖本模块暴露的两个函数：

- `is_vlm_configured(context, provider_id)`：视觉模型是否可用；
- `describe_image(...)`：单图描述。

上游按 base64 把字节交给 VLM；宿主这条链路按**路径**装配图片，因此这里把
字节写进临时文件。压缩与格式校正仍由 `prepare_request_images()` 按核心
规则完成，语义与上游一致。
"""

import os
import tempfile
from pathlib import Path

from astrbot.api import logger
from astrbot.api.provider import Provider
from astrbot.core.provider.entities import ProviderRequest
from astrbot.core.utils.image_input import prepare_request_images
from astrbot.core.utils.media_utils import IMAGE_COMPRESS_DEFAULT_MAX_SIZE

# 高清档把长边上限放大一档换取细节，普通档用核心默认值。
QUALITY_MAX_SIZE = {"normal": None, "high": 2048}


class _TempFileTracker:
    """只提供 `track_temporary_local_file()` 的调用上下文。

    图片装配阶段只需要这一个方法登记待清理的派生文件；这里自行删除，不交给
    宿主的临时文件登记表，因为调用结束后文件立即无用。
    """

    def __init__(self) -> None:
        self.created: list[str] = []

    def track_temporary_local_file(self, path: str) -> None:
        self.created.append(path)

    def cleanup(self) -> None:
        for path in self.created:
            Path(path).unlink(missing_ok=True)


async def describe_image(
    context,
    provider_id: str,
    prompt: str,
    image_bytes: bytes,
    image_format: str,
    *,
    quality: str = "normal",
) -> str:
    """让指定 provider 描述一张图片，返回纯文本描述。"""
    provider = _require_vision_provider(context, provider_id)

    tracker = _TempFileTracker()
    suffix = f".{image_format.lower() or 'png'}"
    fd, raw_path = tempfile.mkstemp(prefix="maibot-image-", suffix=suffix)
    with os.fdopen(fd, "wb") as file_obj:
        file_obj.write(image_bytes)
    source = Path(raw_path)

    request = ProviderRequest(prompt=prompt)
    request.image_urls = [str(source)]
    try:
        await prepare_request_images(
            request,
            tracker,
            max_size=QUALITY_MAX_SIZE.get(quality) or IMAGE_COMPRESS_DEFAULT_MAX_SIZE,
            prepared={},
            supports_image=True,
        )
        if not request.image_urls:
            raise RuntimeError(f"图片无法装配给视觉模型: {provider_id}")
        # `prepare_request_images()` 把「这是动图、帧按阅读顺序拼接」的
        # `<system_notice>` 放进 `extra_user_content_parts`，必须一并传给模型：
        # 只传 `image_urls` 时模型看到 3x3 拼图却不知道那是动画，会把九宫格
        # 当成画面本身的布局来描写。
        response = await provider.text_chat(
            prompt=prompt,
            image_urls=request.image_urls,
            extra_user_content_parts=request.extra_user_content_parts,
        )
    finally:
        source.unlink(missing_ok=True)
        tracker.cleanup()

    return (response.completion_text or "").strip()


def is_vlm_configured(context, provider_id: str) -> bool:
    """判断给定 provider 是否可用作视觉模型。"""
    if not provider_id:
        logger.info("[MaiBot] 未配置视觉 provider，跳过图片识别")
        return False
    provider = context.get_provider_by_id(provider_id)
    if not isinstance(provider, Provider):
        logger.warning(f"[MaiBot] 视觉 provider `{provider_id}` 不存在")
        return False
    modalities = provider.provider_config.get("modalities")
    if modalities and "image" not in modalities:
        logger.warning(f"[MaiBot] 视觉 provider `{provider_id}` 未声明 image 能力")
        return False
    return True


def _require_vision_provider(context, provider_id: str) -> Provider:
    if not provider_id:
        raise ValueError("未配置视觉 provider")
    provider = context.get_provider_by_id(provider_id)
    if not isinstance(provider, Provider):
        raise ValueError(f"视觉 provider `{provider_id}` 不存在或不是聊天模型")
    modalities = provider.provider_config.get("modalities")
    if modalities and "image" not in modalities:
        raise ValueError(f"视觉 provider `{provider_id}` 未声明 image 能力")
    return provider


__all__ = ["describe_image", "is_vlm_configured"]