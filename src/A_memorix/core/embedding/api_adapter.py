"""
请求式嵌入 API 适配器。

统一记忆插件内部的维度控制语义：
- 对外公开 `embedding.dimension` 与 `embedding.dimension_request_mode`
- 维度模式控制本地校验和缓存；实际请求参数由 AstrBot Provider 配置决定
"""

from __future__ import annotations

from aiohttp import ClientConnectionError
from httpx import TransportError
from openai import APIConnectionError
from threading import Lock
from typing import Any, Dict, List, Optional, Tuple, Union
import asyncio
import hashlib
import json
import numpy as np
import time

from .....astrbot_compat.adapters.memory import get_plugin
from ....common.logger import get_logger

logger = get_logger("A_Memorix.EmbeddingAPIAdapter")


class EmbeddingAPIAdapter:
    """适配宿主 embedding 请求接口。"""

    _GLOBAL_DIMENSION_CACHE: Dict[str, Tuple[int, str, str]] = {}
    TEXT_EMBEDDING_CACHE_MAX_ENTRIES = 2048
    _GLOBAL_TEXT_EMBEDDING_CACHE: Dict[Tuple[str, int, str], np.ndarray] = {}
    _TEXT_CACHE_LOCK = Lock()

    def __init__(
        self,
        batch_size: int = 32,
        max_concurrent: int = 5,
        default_dimension: int = 1024,
        enable_cache: bool = False,
        model_name: str = "auto",
        dimension_request_mode: str = "explicit",
        retry_config: Optional[dict] = None,
    ) -> None:
        self.batch_size = max(1, int(batch_size))
        self.max_concurrent = max(1, int(max_concurrent))
        self.default_dimension = max(1, int(default_dimension))
        self.enable_cache = bool(enable_cache)
        self.model_name = str(model_name or "auto")
        self.dimension_request_mode = self._normalize_dimension_request_mode(dimension_request_mode)

        self.retry_config = retry_config or {}
        self.max_attempts = max(1, int(self.retry_config.get("max_attempts", 5)))
        self.max_wait_seconds = max(0.1, float(self.retry_config.get("max_wait_seconds", 40)))
        self.min_wait_seconds = max(0.1, float(self.retry_config.get("min_wait_seconds", 3)))
        self.backoff_multiplier = max(1.0, float(self.retry_config.get("backoff_multiplier", 3)))

        self._dimension: Optional[int] = None
        self._dimension_detected = False
        self._total_encoded = 0
        self._total_errors = 0
        self._total_time = 0.0
        self._last_success_model_name = ""
        self._last_success_primary_model_name = ""
        self._last_success_provider_name = ""
        self._last_success_dimension: Optional[int] = None
        self._last_configuration_key = ""

        logger.debug(
            "Embedding 初始化: "
            f"batch={self.batch_size}, "
            f"concurrent={self.max_concurrent}, "
            f"dim={self.default_dimension}, "
            f"model={self.model_name}, "
            f"dimension_request_mode={self.dimension_request_mode}"
        )

    def _resolve_candidate_model_names(self) -> List[str]:
        name = get_plugin()._embedding_model_name()
        if self.model_name != "auto" and self.model_name != name:
            raise ValueError(f"指定嵌入模型 {self.model_name} 与宿主候选模型 {name} 不符")
        return [name] if name else []

    @staticmethod
    def _fingerprint_hash(payload: Dict[str, Any]) -> str:
        normalized = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
        return f"sha256:{digest}"

    def _resolve_model_provider_name(self, model_name: str) -> str:
        provider = get_plugin()._embedding_provider()
        if provider is None or get_plugin().embedding_service.model_name(provider) != model_name:
            return ""
        return str(provider.provider_config["id"])

    def get_embedding_fingerprint(
        self, *, dimension: Optional[int] = None, model_name: Optional[str] = None, provider_name: str = "",
    ) -> Dict[str, Any]:
        """返回当前适配器所用向量空间的精简指纹。"""
        effective_dimension = max(1, int(dimension or self._last_success_dimension or self.get_embedding_dimension()))
        model_token = str(model_name if model_name is not None else self._last_success_model_name).strip()
        provider_token = provider_name or (
            self._resolve_model_provider_name(model_token) if model_name is not None
            else str(self._last_success_provider_name).strip()
        )
        source = "observed" if model_name is None and model_token else "configured"
        candidate_names = self._resolve_candidate_model_names()
        if not model_token:
            model_token = str(self.model_name or "auto").strip() or "auto"
            if model_token == "auto" and candidate_names:
                model_token = candidate_names[0]
            if model_token != "auto":
                provider_token = self._resolve_model_provider_name(model_token)
        if model_token == "auto":
            provider_token = ""

        compare_payload: Dict[str, Any] = {
            "model": model_token,
            "provider": provider_token,
            "dimension": effective_dimension,
            "dimension_request_mode": self.dimension_request_mode,
        }
        if model_token == "auto":
            compare_payload["candidate_models"] = candidate_names
        else:
            providers = get_plugin().embedding_service.candidates()
            config = next((p.provider_config for p in providers if p.provider_config["id"] == provider_token), None)
            if config is None:
                raise ValueError(f"嵌入模型 {model_token} 的 Provider {provider_token} 不在当前候选中")
            compare_payload["model_identifier"] = model_token
            compare_payload["base_url"] = str(config.get("api_base") or config.get("base_url") or "").rstrip("/")
            extra_params = dict(config.get("extra_params") or {})
            extra_params.pop("dimensions", None)
            extra_params.pop("output_dimensionality", None)
            if extra_params:
                compare_payload["extra_params"] = extra_params

        provider_hash = self._fingerprint_hash(compare_payload)
        space_hash = provider_hash
        # 同一候选组共用索引，但观测信息和文本缓存必须能区分实际响应端点。
        if source == "observed" and provider_token != self._resolve_model_provider_name(model_token):
            space_hash = self.get_embedding_fingerprint(dimension=effective_dimension, model_name=model_token)["hash"]
        return {
            "version": 2,
            "hash": space_hash,
            "provider_hash": provider_hash,
            "model": model_token,
            "provider": provider_token,
            "dimension": effective_dimension,
            "dimension_request_mode": self.dimension_request_mode,
            "source": source,
            "model_identifier": compare_payload.get("model_identifier", ""),
            "base_url": compare_payload.get("base_url", ""),
        }

    def get_requested_dimension(self) -> int:
        if self._dimension is not None:
            return int(self._dimension)
        return int(self.default_dimension)

    @staticmethod
    def _normalize_dimension_override(dimensions: Optional[int]) -> Optional[int]:
        if dimensions is None:
            return None
        return max(1, int(dimensions))

    def _resolve_canonical_dimension(self, dimensions: Optional[int] = None) -> int:
        override = self._normalize_dimension_override(dimensions)
        if override is not None:
            return override
        return self.get_requested_dimension()

    @staticmethod
    def _normalize_dimension_request_mode(mode: str) -> str:
        normalized = str(mode or "explicit").strip().lower()
        if normalized in {"auto", "explicit", "on_demand", "on-demand"}:
            return "explicit"
        if normalized in {"always", "force", "forced"}:
            return "always"
        if normalized in {"never", "none", "natural"}:
            return "never"
        logger.warning(f"未知 embedding.dimension_request_mode={mode!r}，回退 explicit")
        return "explicit"

    def _should_include_dimension(self, dimensions: Optional[int], include_dimension: bool) -> bool:
        if not include_dimension:
            return False
        if self.dimension_request_mode == "never":
            return False
        if self.dimension_request_mode == "always":
            return True
        return dimensions is not None

    @staticmethod
    def _validate_embedding_vector(embedding: Any, *, source: str) -> np.ndarray:
        array = np.asarray(embedding, dtype=np.float32)
        if array.ndim != 1:
            raise RuntimeError(f"{source} 返回的 embedding 维度非法: ndim={array.ndim}")
        if array.size <= 0:
            raise RuntimeError(f"{source} 返回了空 embedding")
        if not np.all(np.isfinite(array)):
            raise RuntimeError(f"{source} 返回了非有限 embedding 值")
        return array

    async def _get_embedding_direct(
        self,
        text: str,
        dimensions: Optional[int] = None,
        *,
        include_dimension: bool = True,
        use_cache: bool = False,
    ) -> List[float]:
        candidate_names = self._resolve_candidate_model_names()
        if not candidate_names:
            raise RuntimeError("embedding 任务未配置模型")

        service = get_plugin().embedding_service
        candidate_name = candidate_names[0]
        provider_name = self._resolve_model_provider_name(candidate_name)
        # 每个响应使用自己的模型身份，不能读取其他并发请求更新的 last_success。
        cache_enabled = self.enable_cache and use_cache
        vector = None
        if cache_enabled:
            cache_key = self._embedding_cache_key(
                text, dimensions, model_name=candidate_name, provider_name=provider_name, include_dimension=include_dimension,
            )
            with self._TEXT_CACHE_LOCK:
                cached = self._GLOBAL_TEXT_EMBEDDING_CACHE.pop(cache_key, None)
                if cached is not None:
                    self._GLOBAL_TEXT_EMBEDDING_CACHE[cache_key] = cached
                    vector = cached.copy()
        if vector is None:
            retriable = (ConnectionError, TimeoutError, APIConnectionError, ClientConnectionError, TransportError)
            for attempt in range(1, self.max_attempts + 1):
                try:
                    vectors, provider = await service.request_embeddings(
                        [text], dimensions=dimensions if include_dimension else None,
                    )
                    break
                except (*retriable, ExceptionGroup) as exc:
                    if isinstance(exc, ExceptionGroup) and exc.split(retriable)[1] is not None:
                        raise
                    if attempt == self.max_attempts:
                        raise
                    wait_seconds = min(
                        self.max_wait_seconds, self.min_wait_seconds * self.backoff_multiplier ** (attempt - 1),
                    )
                    logger.warning(
                        f"Embedding 请求失败，重试 {attempt}/{self.max_attempts - 1}，{wait_seconds:.1f}s 后重试: {exc}"
                    )
                    await asyncio.sleep(wait_seconds)
                    if (
                        service is not get_plugin().embedding_service
                        or candidate_names != self._resolve_candidate_model_names()
                    ):
                        raise RuntimeError("嵌入重试期间宿主模型配置已变更") from exc
            provider_name = str(provider.provider_config["id"])
            vector = self._validate_embedding_vector(vectors[0], source=f"embedding 模型 {candidate_name}")
            if cache_enabled:
                cache_key = self._embedding_cache_key(
                    text, dimensions, model_name=candidate_name, provider_name=provider_name,
                    include_dimension=include_dimension,
                )
                with self._TEXT_CACHE_LOCK:
                    self._GLOBAL_TEXT_EMBEDDING_CACHE.pop(cache_key, None)
                    self._GLOBAL_TEXT_EMBEDDING_CACHE[cache_key] = vector.copy()
                    while len(self._GLOBAL_TEXT_EMBEDDING_CACHE) > self.TEXT_EMBEDDING_CACHE_MAX_ENTRIES:
                        del self._GLOBAL_TEXT_EMBEDDING_CACHE[next(iter(self._GLOBAL_TEXT_EMBEDDING_CACHE))]
        self._last_success_model_name = candidate_name
        self._last_success_primary_model_name = candidate_name
        self._last_success_provider_name = provider_name
        self._last_success_dimension = int(vector.size)
        return vector.tolist()

    def get_embedding_configuration_key(self) -> str:
        """复用向量库指纹规则；首选模型变化立即生效，备用顺序不改变当前身份。"""
        candidates = self._resolve_candidate_model_names()
        primary = candidates[0] if candidates else "auto"
        model = self._last_success_model_name
        if model not in candidates or primary != self._last_success_primary_model_name:
            model = primary
        return self.get_embedding_fingerprint(model_name=model)["hash"]

    def _dimension_cache_key(self) -> str:
        candidates = self._resolve_candidate_model_names()
        return self.get_embedding_fingerprint(
            dimension=self.default_dimension, model_name=candidates[0] if candidates else "auto"
        )["hash"]

    def _embedding_cache_key(
        self, text: str, dimensions: Optional[int], *, model_name: str, provider_name: str, include_dimension: bool = True,
    ) -> Tuple[str, int, str]:
        """按实际模型、请求维度语义和正文隔离缓存，不把备用结果归到候选列表。"""
        requested_dimension = self._resolve_canonical_dimension(dimensions)
        identity = self._fingerprint_hash({
            "model": self.get_embedding_fingerprint(
                dimension=requested_dimension, model_name=model_name, provider_name=provider_name,
            )["hash"],
            "include_dimension": self._should_include_dimension(dimensions, include_dimension),
        })
        return (identity, int(requested_dimension), str(text or ""))

    async def _detect_dimension(self) -> int:
        configuration_key = self._dimension_cache_key()
        if configuration_key != self._last_configuration_key:
            self._dimension_detected = False
            self._dimension = None
            self._last_success_model_name = ""
            self._last_success_provider_name = ""
            self._last_success_dimension = None
            self._last_configuration_key = configuration_key
        if self._dimension_detected and self._dimension is not None:
            return self._dimension

        cached_detection = self._GLOBAL_DIMENSION_CACHE.get(configuration_key)
        if cached_detection is not None:
            self._dimension, self._last_success_model_name, self._last_success_provider_name = cached_detection
            self._last_success_dimension = self._dimension
            self._last_success_primary_model_name = self._resolve_candidate_model_names()[0]
            self._dimension_detected = True
            logger.debug(f"嵌入维度命中进程缓存: {self._dimension}")
            return self._dimension

        logger.info("检测嵌入维度...")
        explicit = self.dimension_request_mode == "always"
        test_embedding = await self._get_embedding_direct(
            "test", dimensions=self.default_dimension if explicit else None, include_dimension=explicit,
        )
        self._dimension = len(test_embedding)
        self._dimension_detected = True
        # 模型身份和维度来自同一次探测，备用响应不能写入主模型的探测缓存。
        if self._last_success_provider_name == self._resolve_model_provider_name(self._last_success_model_name):
            self._GLOBAL_DIMENSION_CACHE[configuration_key] = (
                self._dimension, self._last_success_model_name, self._last_success_provider_name,
            )
        logger.info(f"嵌入维度: {self._dimension}")
        return self._dimension

    async def encode(
        self,
        texts: Union[str, List[str]],
        batch_size: Optional[int] = None,
        show_progress: bool = False,
        normalize: bool = True,
        dimensions: Optional[int] = None,
        *,
        use_cache: bool = True,
    ) -> np.ndarray:
        del show_progress
        del normalize

        start_time = time.time()
        if dimensions is None or self.dimension_request_mode == "never":
            target_dim = int(await self._detect_dimension())
            requested_dimension = (
                None if self.dimension_request_mode != "always" else self._resolve_canonical_dimension()
            )
        else:
            target_dim = self._resolve_canonical_dimension(dimensions)
            requested_dimension = target_dim

        if isinstance(texts, str):
            normalized_texts = [texts]
            single_input = True
        else:
            normalized_texts = list(texts or [])
            single_input = False

        if not normalized_texts:
            empty = np.zeros((0, target_dim), dtype=np.float32)
            return empty[0] if single_input else empty

        if batch_size is None:
            batch_size = self.batch_size

        try:
            embeddings = await self._encode_batch_internal(
                normalized_texts,
                batch_size=max(1, int(batch_size)),
                dimensions=requested_dimension,
                use_cache=use_cache,
            )
            if embeddings.ndim == 1:
                embeddings = embeddings.reshape(1, -1)
            self._total_encoded += len(normalized_texts)
            elapsed = time.time() - start_time
            self._total_time += elapsed
            logger.debug(
                "编码完成: "
                f"{len(normalized_texts)} 个文本, "
                f"耗时 {elapsed:.2f}s, "
                f"平均 {elapsed / max(1, len(normalized_texts)):.3f}s/文本"
            )
            return embeddings[0] if single_input else embeddings
        except Exception as exc:
            self._total_errors += 1
            logger.error(f"编码失败: {exc}")
            raise RuntimeError(f"embedding encode failed: {exc}") from exc

    async def _encode_batch_internal(
        self,
        texts: List[str],
        batch_size: int,
        dimensions: Optional[int] = None,
        use_cache: bool = True,
    ) -> np.ndarray:
        cache_enabled = self.enable_cache and use_cache
        all_embeddings: List[np.ndarray] = []
        for offset in range(0, len(texts), batch_size):
            batch = texts[offset : offset + batch_size]
            batch_results: List[Tuple[int, np.ndarray]] = []

            semaphore = asyncio.Semaphore(self.max_concurrent)

            async def encode_with_semaphore(
                text: str,
                batch_index: int,
                absolute_index: int,
                _semaphore: asyncio.Semaphore = semaphore,
            ):
                async with _semaphore:
                    embedding = await self._get_embedding_direct(text, dimensions=dimensions, use_cache=cache_enabled)
                    if embedding is None:
                        raise RuntimeError(f"文本 {absolute_index} 编码失败：embedding 返回为空")
                    vector = self._validate_embedding_vector(
                        embedding,
                        source=f"文本 {absolute_index}",
                    )
                    return batch_index, vector

            tasks = [encode_with_semaphore(text, index, offset + index) for index, text in enumerate(batch)]
            results = await asyncio.gather(*tasks, return_exceptions=True)
            errors = [result for result in results if isinstance(result, BaseException)]
            normalized_results: List[Tuple[int, np.ndarray]] = []
            for result in results:
                if isinstance(result, BaseException):
                    continue
                batch_index, vector = result
                normalized_results.append((batch_index, vector))

            if errors:
                raise errors[0]
            batch_results.extend(normalized_results)
            batch_results.sort(key=lambda item: item[0])
            all_embeddings.extend(emb for _, emb in batch_results)

        return np.array(all_embeddings, dtype=np.float32)

    async def encode_batch(
        self,
        texts: List[str],
        batch_size: Optional[int] = None,
        num_workers: Optional[int] = None,
        show_progress: bool = False,
        dimensions: Optional[int] = None,
        *,
        use_cache: bool = True,
    ) -> np.ndarray:
        del show_progress
        if num_workers is not None:
            previous = self.max_concurrent
            self.max_concurrent = max(1, int(num_workers))
            try:
                return await self.encode(texts, batch_size=batch_size, dimensions=dimensions, use_cache=use_cache)
            finally:
                self.max_concurrent = previous
        return await self.encode(texts, batch_size=batch_size, dimensions=dimensions, use_cache=use_cache)

    def get_embedding_dimension(self) -> int:
        if self._dimension is not None:
            return self._dimension
        logger.warning(f"维度尚未检测，返回 configured_dimension: {self.default_dimension}")
        return self.default_dimension

    def get_model_info(self) -> dict:
        effective_dimension = self.get_embedding_dimension()
        return {
            "model_name": self.model_name,
            "dimension": effective_dimension,
            "configured_dimension": int(self.default_dimension),
            "requested_dimension": int(self.get_requested_dimension()),
            "detected_dimension": int(self._dimension or 0),
            "dimension_detected": self._dimension_detected,
            "dimension_request_mode": self.dimension_request_mode,
            "batch_size": self.batch_size,
            "max_concurrent": self.max_concurrent,
            "total_encoded": self._total_encoded,
            "total_errors": self._total_errors,
            "avg_time_per_text": self._total_time / self._total_encoded if self._total_encoded else 0.0,
        }

    def get_statistics(self) -> dict:
        return self.get_model_info()

    @property
    def is_model_loaded(self) -> bool:
        return True

    def __repr__(self) -> str:
        return (
            "EmbeddingAPIAdapter("
            f"configured={self.default_dimension}, "
            f"requested={self.get_requested_dimension()}, "
            f"detected={self._dimension or 0}, "
            f"dimension_request_mode={self.dimension_request_mode}, "
            f"encoded={self._total_encoded})"
        )


def create_embedding_api_adapter(
    batch_size: int = 32,
    max_concurrent: int = 5,
    default_dimension: int = 1024,
    enable_cache: bool = False,
    model_name: str = "auto",
    dimension_request_mode: str = "explicit",
    retry_config: Optional[dict] = None,
) -> EmbeddingAPIAdapter:
    return EmbeddingAPIAdapter(
        batch_size=batch_size,
        max_concurrent=max_concurrent,
        default_dimension=default_dimension,
        enable_cache=enable_cache,
        model_name=model_name,
        dimension_request_mode=dimension_request_mode,
        retry_config=retry_config,
    )
