"""在宿主提供的同一向量空间内按配置顺序请求嵌入。"""

from astrbot.core.provider.provider import EmbeddingProvider
from astrbot.core.star.context import Context
from typing import Any, Dict, List, Literal, Optional, Tuple, overload
import asyncio
import numpy as np

from ..common.data_models.embedding_service_data_models import EmbeddingResult
from ..common.embedding_identity import build_embedding_fingerprint
from ..common.logger import get_logger

logger = get_logger("embedding_service")


class EmbeddingService:
    def __init__(self, context: Context, provider_ids: str) -> None:
        self.context = context
        self.provider_ids = list(dict.fromkeys(
            item.strip() for item in provider_ids.replace("，", ",").replace("\n", ",").split(",") if item.strip()
        ))

    @staticmethod
    def model_name(provider: EmbeddingProvider) -> str:
        # 兼容已有向量指纹。宿主有些实现只在配置里记录模型名。
        config = provider.provider_config
        for key in ("embedding_model", "model", "model_name", "id"):
            if value := str(config.get(key) or "").strip():
                return value
        raise ValueError("嵌入模型缺少模型名和 Provider ID")

    def candidates(self) -> List[EmbeddingProvider]:
        providers = self.context.get_all_embedding_providers()
        if not self.provider_ids:
            return providers[:1]
        available = {provider.provider_config["id"]: provider for provider in providers}
        missing = [pid for pid in self.provider_ids if pid not in available]
        if missing:
            raise ValueError(f"未加载指定的嵌入 Provider：{', '.join(missing)}")
        selected = [available[pid] for pid in self.provider_ids]
        primary = selected[0]
        for candidate in selected[1:]:
            if self.model_name(candidate) != self.model_name(primary):
                raise ValueError("候选嵌入 Provider 必须使用同一个模型，不能跨向量空间重试")
            if primary.get_dim() <= 0 or candidate.get_dim() != primary.get_dim():
                raise ValueError("候选嵌入 Provider 必须显式配置相同的正整数维度")
        return selected

    async def get_embeddings(self, texts: List[str], *, dimensions: Optional[int] = None) -> List[List[float]]:
        vectors, _ = await self._request_embeddings(texts, dimensions=dimensions)
        return vectors

    async def _request_embeddings(
        self, texts: List[str], *, dimensions: Optional[int] = None,
    ) -> Tuple[List[List[float]], EmbeddingProvider]:
        candidates = self.candidates()
        if not candidates:
            raise RuntimeError("embedding 任务未配置模型")
        configured = candidates[0].get_dim()
        if dimensions is not None and configured > 0 and dimensions != configured:
            raise ValueError(f"请求维度 {dimensions} 与宿主嵌入模型维度 {configured} 不符")
        expected = dimensions or configured
        primary_model = self.model_name(candidates[0])
        failures: List[Exception] = []
        for provider in candidates:
            try:
                # AstrBot 的 get_embeddings 只接收文本；是否发送 dimensions 由模型页决定。
                vectors = await provider.get_embeddings(texts)
                if self.model_name(provider) != primary_model or provider.get_dim() != configured:
                    raise RuntimeError("嵌入请求期间宿主模型或维度已变更")
                matrix = np.asarray(vectors, dtype=np.float32)
                if matrix.ndim != 2 or matrix.shape[0] != len(texts) or not matrix.shape[1]:
                    raise ValueError(f"Embedding 返回形状错误：{matrix.shape}")
                if expected > 0 and matrix.shape[1] != expected:
                    raise ValueError(f"Embedding 返回维度 {matrix.shape[1]}，期望 {expected}")
                if not np.all(np.isfinite(matrix)):
                    raise ValueError("Embedding 返回非有限值")
                return vectors, provider
            except Exception as exc:
                provider_id = provider.provider_config["id"]
                logger.warning(f"[MaiBot] 嵌入请求失败：{provider_id}: {exc}")
                exc.add_note(f"嵌入 Provider：{provider_id}")
                failures.append(exc)
        if len(failures) == 1:
            raise failures[0]
        raise ExceptionGroup("所有候选嵌入请求失败", failures)

    def resolve_embedding_model_fingerprint(
        self, *, model_name: str, model_identifier: str, api_provider: str, dimension: int,
    ) -> Dict[str, Any]:
        """按实际命中的宿主 Provider 生成表达向量空间身份。"""
        providers = {item.provider_config["id"]: item for item in self.candidates()}
        config = providers[api_provider].provider_config
        return build_embedding_fingerprint(
            model=model_name, provider=api_provider, model_identifier=model_identifier,
            base_url=str(config.get("api_base") or config.get("base_url") or ""), dimension=dimension,
            dimension_request_mode="provider", extra_params=config.get("extra_params", {}),
        )

    async def embed_text(self, embedding_input: str, *, session_id: str = "") -> EmbeddingResult:
        """保留实际返回向量的模型和 Provider 身份，供索引逐项校验。"""
        vectors, provider = await self._request_embeddings([embedding_input])
        name = self.model_name(provider)
        return EmbeddingResult(
            embedding=vectors[0], model_name=name, model_identifier=name, api_provider=provider.provider_config["id"],
        )

    @overload
    async def embed_texts(
        self,
        embedding_inputs: List[str],
        max_concurrent: int | None = None,
        *,
        session_id: str = "",
        return_exceptions: Literal[False] = False,
    ) -> List[EmbeddingResult]: ...

    @overload
    async def embed_texts(
        self,
        embedding_inputs: List[str],
        max_concurrent: int | None = None,
        *,
        session_id: str = "",
        return_exceptions: Literal[True],
    ) -> List[EmbeddingResult | BaseException]: ...

    async def embed_texts(
        self,
        embedding_inputs: List[str],
        max_concurrent: int | None = None,
        *,
        session_id: str = "",
        return_exceptions: bool = False,
    ) -> List[EmbeddingResult | BaseException]:
        """批量生成文本嵌入向量。

        Args:
            embedding_inputs: 待编码的文本列表。
            max_concurrent: 最大并发数；未提供时按串行执行。
            return_exceptions: 是否按输入位置返回单条异常，供允许局部失败的上层使用。

        Returns:
            List[EmbeddingResult | BaseException]: 与输入顺序一致的嵌入结果；
                仅当 ``return_exceptions=True`` 时包含异常。
        """
        if not embedding_inputs:
            return []

        safe_max_concurrent = max(1, int(max_concurrent or 1))
        if safe_max_concurrent == 1:
            results: List[EmbeddingResult | BaseException] = []
            for embedding_input in embedding_inputs:
                try:
                    results.append(await self.embed_text(embedding_input, session_id=session_id))
                except Exception as exc:
                    if not return_exceptions:
                        raise
                    results.append(exc)
            return results

        semaphore = asyncio.Semaphore(safe_max_concurrent)

        async def _embed_one(index: int, embedding_input: str) -> tuple[int, EmbeddingResult]:
            """执行单条嵌入并保留原始顺序索引。

            Args:
                index: 原始输入索引。
                embedding_input: 待编码的文本内容。

            Returns:
                tuple[int, EmbeddingResult]: 输入索引与对应嵌入结果。
            """
            async with semaphore:
                result = await self.embed_text(embedding_input, session_id=session_id)
                return index, result

        gathered_results = await asyncio.gather(
            *[_embed_one(index, embedding_input) for index, embedding_input in enumerate(embedding_inputs)],
            return_exceptions=return_exceptions,
        )
        if return_exceptions:
            results: List[EmbeddingResult | BaseException] = []
            for expected_index, gathered_result in enumerate(gathered_results):
                if isinstance(gathered_result, BaseException):
                    results.append(gathered_result)
                    continue
                result_index, result = gathered_result
                if result_index != expected_index:
                    raise RuntimeError(
                        f"Embedding 批量结果顺序异常: expected={expected_index}, actual={result_index}"
                    )
                results.append(result)
            return results

        ordered_results = list(gathered_results)
        ordered_results.sort(key=lambda item: item[0])
        return [result for _, result in ordered_results]
