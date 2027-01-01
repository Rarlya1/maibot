"""表达向量的宿主接入层，负责配置通知和后台任务生命周期。"""

from typing import Any, Dict, List
import json

from ..chat.replyer.expression_vector_index import ExpressionVectorIndex, ExpressionVectorIndexUpsertItem
from ..common.logger import get_logger
from ..config.config import global_config
from ..storage import MemoryStore
from .embedding_service import EmbeddingService

logger = get_logger("expression_vector_service")


class ExpressionVectorService:
    """将宿主配置变化传递给表达索引，不参与其索引重建实现。"""

    def __init__(self, store: MemoryStore, embedding_service: EmbeddingService) -> None:
        self.index = ExpressionVectorIndex(store, embedding_service)
        self.index_path = str(self.index.resolve_project_path("expression_selection/expression_vector_index.json"))
        self._signature = ""

    def start(self, embedding_service: EmbeddingService) -> None:
        """宿主加载完成或保存配置时刷新标定，保持同一实例的写锁和后台任务。"""
        self.index.embedding_service = embedding_service
        enabled = global_config.expression.use_vector_expression
        candidates = []
        if enabled:
            for provider in embedding_service.candidates():
                config = provider.provider_config
                candidates.append({
                    "name": embedding_service.model_name(provider), "provider": config["id"],
                    "base_url": str(config.get("api_base") or config.get("base_url") or "").rstrip("/"),
                    "dimension": provider.get_dim(), "extra_params": config.get("extra_params", {}),
                })
        signature = json.dumps({"models": candidates, "use_vector_expression": enabled}, sort_keys=True)
        if signature == self._signature:
            return
        self._signature = signature
        # 回调只刷新缓存和唤醒任务，不等待嵌入请求或索引重建。
        self.index.request_history_backfill(index_path=self.index_path, enabled=enabled and bool(candidates))

    async def stop(self) -> None:
        self._signature = ""
        await self.index.stop_history_backfill()

    async def sync_expressions(self, rows: List[dict]) -> None:
        """表达学习或审核恢复成功后，批量维护表达向量索引。"""
        if not global_config.expression.use_vector_expression or not rows:
            return
        items = [
            ExpressionVectorIndexUpsertItem(
                id=row["id"], situation=row["situation"], style=row["style"], count=int(row["weight"]),
                session_id=row["session_id"], checked=bool(row["checked"]), modified_by=row["modified_by"] or "",
            ) for row in rows
        ]
        try:
            await self.index.upsert_expressions(index_path=self.index_path, expressions=items)
        except Exception:
            # 表达数据库写入是主流程，向量索引是可从数据库重建的派生数据。
            # 索引同步的系统性错误必须完整记录，但不应把已成功的表达学习改报为失败。
            logger.exception(f"表达向量索引同步失败，已保留数据库学习结果: count={len(items)}")

    async def list_vector_spaces(self) -> Dict[str, Any]:
        config = global_config.expression
        return await self.index.list_vector_spaces(
            index_path=self.index_path, enabled=config.use_vector_expression,
        )

    async def delete_vector_space(self, space_id: str) -> Dict[str, Any]:
        config = global_config.expression
        return await self.index.delete_vector_space(
            index_path=self.index_path, space_id=space_id, enabled=config.use_vector_expression,
        )
