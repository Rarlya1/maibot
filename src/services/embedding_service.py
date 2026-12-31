"""在宿主提供的同一向量空间内按配置顺序请求嵌入。"""

from astrbot.core.provider.provider import EmbeddingProvider
from astrbot.core.star.context import Context
from typing import List, Optional
import numpy as np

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
                return vectors
            except Exception as exc:
                provider_id = provider.provider_config["id"]
                logger.warning(f"[MaiBot] 嵌入请求失败：{provider_id}: {exc}")
                exc.add_note(f"嵌入 Provider：{provider_id}")
                failures.append(exc)
        if len(failures) == 1:
            raise failures[0]
        raise ExceptionGroup("所有候选嵌入请求失败", failures)
