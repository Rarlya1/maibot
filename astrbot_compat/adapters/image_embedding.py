"""图片嵌入模型调用的宿主适配。

上游 `A_memorix/core/image/embedder.py` 的 `HostImageEmbedder` 通过 MaiBot 自有的
`EmbeddingServiceClient` 发请求。AstrBot 的 `EmbeddingProvider` 只有文本接口
（`get_embedding(s)`），没有图片嵌入，也没有独立的图片嵌入模型配置项——
上游同样没有这一项，它复用 embedding 任务配置的同一个 Provider。

因此这里保持上游口径：**不新增配置**，直接复用 AstrBot 已配置的 embedding
provider，从它身上取 `base_url` / `api_key` / 模型名，再按上游
`image_embedding_protocols` 的规则发图片嵌入请求。

本模块只提供「一次请求」的传输实现；探测、归一化与指纹仍由上游
`embedder.py` 负责，`src/` 侧只依赖注入进来的 `transport`，不 import astrbot。

协议选择顺序与上游 `LLMServiceClient.get_image_embedding()` 一致：

1. 显式给了 `image_embedding_input` / `image_embedding_body` 模板 → OpenAI 兼容模板协议；
2. 官方百炼 / 豆包域名 → 各自原生多模态协议；
3. 硅基流动官方地址 → `/embeddings` + `{"image": "{data_uri}"}` 模板；
4. 其余地址 → 报错，与上游一致（不猜测协议）。
"""

from dataclasses import dataclass
from typing import Any, Dict, Mapping

import base64
import hashlib
import json

import httpx

from .image_embedding_protocols import (
    build_compatible_image_embedding_fingerprint,
    build_native_image_embedding_fingerprint,
    build_native_image_embedding_request,
    normalize_openai_base_url,
    parse_native_image_embedding_response,
    resolve_compatible_image_embedding_input,
    resolve_native_image_embedding_protocol,
    validate_image_embedding_transport,
)

# 图片嵌入请求的超时。宿主 embedding provider 的超时是给文本准备的，图片上传
# 明显更慢，但检索必须在一次回复的时间预算内结束，不能无限等待。
DEFAULT_TIMEOUT_SECONDS = 30.0


@dataclass(frozen=True)
class ImageEmbeddingResponse:
    """一次图片嵌入调用的结果，字段与上游 `LLMEmbeddingResult` 对齐。"""

    embedding: list[float]
    model_identifier: str
    api_provider: str
    request_protocol_hash: str


class AstrBotImageEmbeddingTransport:
    """用 AstrBot 已配置的 embedding provider 发图片嵌入请求。

    provider 在每次调用时按需取用：模型页可能在运行期切换 embedding provider，
    固定住实例会让切换后的配置不生效。未配置时直接抛错，由上游 `probe()`
    把状态记为 `unavailable`——这与上游「没有图片嵌入能力时相似图不可用」一致。
    """

    def __init__(self, context, *, timeout: float = DEFAULT_TIMEOUT_SECONDS) -> None:
        self.context = context
        self.timeout = float(timeout)

    def _resolve(self) -> tuple[Dict[str, Any], str, str]:
        providers = self.context.get_all_embedding_providers()
        if not providers:
            raise RuntimeError("未配置 embedding provider，图片相似检索不可用")
        provider = providers[0]
        config = getattr(provider, "provider_config", None)
        config = dict(config) if isinstance(config, dict) else {}
        base_url = normalize_openai_base_url(str(config.get("embedding_api_base") or ""))
        model = str(config.get("embedding_model") or getattr(provider, "model", "") or "")
        return config, base_url, model

    async def __call__(self, image_bytes: bytes, *, mime_type: str, preprocess_version: str) -> ImageEmbeddingResponse:
        config, base_url, model = self._resolve()
        self._config = config
        self.base_url = base_url
        self.model = model
        self.api_key = str(config.get("embedding_api_key") or "")
        self._extra_params: Dict[str, Any] = dict(config.get("image_embedding_extra_params") or {})
        validate_image_embedding_transport(self.base_url)
        extra_params = dict(self._extra_params)

        if "image_embedding_input" in extra_params or "image_embedding_body" in extra_params:
            embedding, protocol_hash = await self._post_compatible(
                image_bytes, mime_type=mime_type, extra_params=extra_params
            )
        else:
            native_protocol = resolve_native_image_embedding_protocol(self.base_url)
            if native_protocol is not None:
                embedding, protocol_hash = await self._post_native(
                    image_bytes, mime_type=mime_type, protocol=native_protocol, extra_params=extra_params
                )
            else:
                compatible_input = resolve_compatible_image_embedding_input(self.base_url)
                if compatible_input is None:
                    raise ValueError("图片嵌入必须配置 Provider 对应的 image_embedding_input 或 image_embedding_body")
                extra_params["image_embedding_input"] = compatible_input
                embedding, protocol_hash = await self._post_compatible(
                    image_bytes, mime_type=mime_type, extra_params=extra_params
                )
                protocol_hash = build_compatible_image_embedding_fingerprint(compatible_input, self._extra_params)
        return ImageEmbeddingResponse(
            embedding=embedding,
            model_identifier=self.model,
            api_provider=self.base_url,
            request_protocol_hash=protocol_hash,
        )

    async def _post_native(
        self,
        image_bytes: bytes,
        *,
        mime_type: str,
        protocol: str,
        extra_params: Dict[str, Any],
    ) -> tuple[list[float], str]:
        request = build_native_image_embedding_request(
            protocol,
            base_url=self.base_url,
            model_identifier=self.model,
            image_bytes=image_bytes,
            mime_type=mime_type,
            extra_params=extra_params,
        )
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.post(
                request.endpoint_url,
                json=request.payload,
                headers={**self._auth_headers(), **request.extra_headers},
                params=request.extra_query or None,
            )
        response.raise_for_status()
        parsed = parse_native_image_embedding_response(protocol, response.json())
        return parsed.embedding, build_native_image_embedding_fingerprint(request, self.model)

    async def _post_compatible(
        self,
        image_bytes: bytes,
        *,
        mime_type: str,
        extra_params: Dict[str, Any],
    ) -> tuple[list[float], str]:
        """OpenAI 兼容模板协议：图片按模板渲染后塞进 `input`。"""
        params = dict(extra_params)
        input_template = params.pop("image_embedding_input", None)
        body_template = params.pop("image_embedding_body", None)
        encoded = base64.b64encode(image_bytes).decode("ascii")
        replacements = {
            "base64": encoded,
            "data_uri": f"data:{mime_type};base64,{encoded}",
            "mime_type": mime_type,
        }
        image_input = _render_template(input_template, replacements)
        if body_template is not None:
            rendered_body = _render_template(body_template, replacements)
            if "input" in rendered_body:
                image_input = rendered_body.pop("input")
            params.update(rendered_body)
        if image_input is None:
            raise ValueError("图片嵌入请求模板缺少 input")
        headers = dict(self._auth_headers())
        headers.update({str(key): str(value) for key, value in (params.pop("headers", None) or {}).items()})
        query = params.pop("query", None) or None
        body = {"model": self.model, "input": image_input, **params}
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.post(f"{self.base_url}/embeddings", json=body, headers=headers, params=query)
        response.raise_for_status()
        data = response.json().get("data")
        if not data:
            raise ValueError("图片嵌入响应缺少 data 字段")
        protocol_hash = _compatible_protocol_hash(input_template, body_template, extra_params)
        return [float(item) for item in data[0]["embedding"]], protocol_hash

    def _auth_headers(self) -> Dict[str, str]:
        return {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}


def _compatible_protocol_hash(
    input_template: Any,
    body_template: Any,
    extra_params: Mapping[str, Any],
) -> str:
    """与上游 `get_image_embedding` 的默认指纹算法一致。"""
    return hashlib.sha256(
        json.dumps(
            {
                "input": input_template if isinstance(input_template, dict) else None,
                "body": body_template,
                "task": extra_params.get("task"),
                "dimensions": extra_params.get("dimensions"),
            },
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()


def _render_template(value: Any, replacements: Dict[str, str]) -> Any:
    """递归替换模板里的受控占位符，与上游 `_render_image_embedding_template` 一致。"""
    if isinstance(value, str):
        rendered = value
        for name, replacement in replacements.items():
            rendered = rendered.replace("{" + name + "}", replacement)
        return rendered
    if isinstance(value, list):
        return [_render_template(item, replacements) for item in value]
    if isinstance(value, dict):
        return {str(key): _render_template(item, replacements) for key, item in value.items()}
    return value


def build_image_embedding_transport(context) -> AstrBotImageEmbeddingTransport:
    """构造图片嵌入传输；provider 在调用时解析，配置变更即时生效。"""
    return AstrBotImageEmbeddingTransport(context)


__all__ = [
    "AstrBotImageEmbeddingTransport",
    "ImageEmbeddingResponse",
    "build_image_embedding_transport",
]