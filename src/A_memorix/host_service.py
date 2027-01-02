"""在 AstrBot 插件的事件循环中管理 A_memorix 的独占写者和请求分发。"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any, AsyncIterator, Dict, Optional
import asyncio
import json

from ...astrbot_compat.adapters import memory
from ..common.async_work import run_sync_work
from ..config.config import global_config
from ..person_info.person_info import get_person_id
from ..person_info.reset_session_profiles import reset_session_profiles
from .core.runtime.admin_contracts import (
    AdminContractError,
    dispatch_admin_command,
    is_admin_component,
    parse_admin_command,
)
from .core.runtime.sdk_memory_kernel import SDKMemoryKernel
from .paths import package_root
from .runtime_registry import set_runtime_kernel


class AMemorixHostService:
    def __init__(self, plugin) -> None:
        self.plugin = plugin
        memory.plugin = plugin
        self._lock = asyncio.Lock()
        self._active_calls = 0
        self._idle = asyncio.Event()
        self._idle.set()
        self._kernel: Optional[SDKMemoryKernel] = None
        # 宿主同步发布目标配置，运行中的请求继续持有原 kernel.config。
        self._config: Dict[str, Any] = {}
        self.reload_callbacks = set()
        self._closed = False

    def configure(self, *, candidate_limit: int, similarity_threshold: float) -> None:
        plugin = self.plugin
        cfg = plugin.memory_config
        provider = plugin._embedding_provider()
        dimension = provider.get_dim() if provider is not None else 1024
        retrieval = {
            key: cfg['memory_' + key] for key in (
                'top_k_paragraphs', 'top_k_relations', 'top_k_final', 'alpha',
                'enable_ppr', 'ppr_alpha', 'ppr_timeout_seconds',
            )
        }
        retrieval['sparse'] = {key: cfg['memory_sparse_' + key] for key in ('enabled', 'candidate_k')}
        retrieval['fusion'] = {
            key: cfg['memory_fusion_' + key] for key in ('method', 'rrf_k', 'vector_weight', 'bm25_weight')
        }
        retrieval['search'] = {'graph_recall': {
            key: cfg['memory_graph_recall_' + key] for key in ('enabled', 'max_hop', 'candidate_k')
        }}
        lifecycle = {
            key: cfg['memory_' + key] for key in (
                'half_life_hours', 'prune_threshold', 'revive_threshold', 'freeze_duration_hours',
                'access_reinforcement_alpha', 'access_reinforcement_cooldown_minutes', 'lifecycle_batch_size',
            )
        }
        lifecycle['enabled'] = cfg['memory_lifecycle_enabled']
        lifecycle['base_decay_interval_hours'] = cfg['memory_lifecycle_interval_minutes'] / 60.0
        self._config = {
            'storage': {'data_dir': str(plugin.data_dir / 'a-memorix')},
            'embedding': {
                'dimension': dimension, 'model_name': 'auto',
                'fallback': {'enabled': True, 'allow_metadata_only_write': True},
                'paragraph_vector_backfill': {
                    key: cfg['memory_vector_backfill_' + key]
                    for key in ('enabled', 'interval_seconds', 'batch_size', 'max_retry')
                },
            },
            'retrieval': retrieval,
            'threshold': {
                'enabled': cfg['memory_threshold_enabled'],
                'min_threshold': cfg['memory_threshold_min'], 'max_threshold': cfg['memory_threshold_max'],
                'percentile': cfg['memory_threshold_percentile'], 'std_multiplier': cfg['memory_threshold_std_multiplier'],
                'min_results': cfg['memory_threshold_min_results'],
            },
            'memory': lifecycle,
            'episode': {
                'enabled': cfg['memory_episode_enabled'], 'generation_enabled': cfg['memory_episode_enabled'],
                'max_chars_per_call': cfg['memory_episode_max_chars'],
                'source_time_window_hours': cfg['memory_episode_window_hours'],
            },
            'person_profile': {
                'enabled': cfg['memory_profile_enabled'],
                'refresh_interval_minutes': cfg['memory_profile_refresh_minutes'],
            },
            'image_memory': {
                'enabled': plugin.image_memory_enabled, 'candidate_limit': candidate_limit,
                'similarity_threshold': similarity_threshold, 'job_batch_size': 4, 'job_lease_seconds': 120.0,
                'job_max_retries': 5, 'min_train_threshold': 40,
            },
            'advanced': {'debug': cfg['memory_debug']},
        }
        # 正在重建的向量任务须在排空请求前收到模型变更通知。
        for callback in tuple(self.reload_callbacks):
            callback(('a_memorix',))

    async def _close_kernel(self) -> None:
        if self._kernel is not None:
            await self._idle.wait()
            await self._kernel.shutdown()
            self._kernel = None
            set_runtime_kernel(None)

    async def _ensure_kernel(self) -> SDKMemoryKernel:
        """在入口锁内应用最新配置；初始化期间也可能收到宿主的同步配置更新。"""
        while True:
            if self._closed or not global_config.a_memorix.plugin.enabled:
                await self._close_kernel()
                raise RuntimeError("A_memorix 已关闭")
            config = self._config
            if self._kernel is not None:
                if self._kernel.config == config:
                    return self._kernel
                await self._close_kernel()
                continue
            kernel = SDKMemoryKernel(plugin_root=package_root(), config=config)
            await run_sync_work(reset_session_profiles, kernel.data_dir)
            await kernel.initialize()
            if config != self._config or not global_config.a_memorix.plugin.enabled:
                await kernel.shutdown()
                continue
            self._kernel = kernel
            set_runtime_kernel(kernel)
            return kernel

    async def get_kernel(self) -> SDKMemoryKernel:
        async with self._lock:
            return await self._ensure_kernel()

    @asynccontextmanager
    async def use_kernel(self) -> AsyncIterator[SDKMemoryKernel]:
        """请求并发运行；换库和关库在入口锁内等待最后一个使用者退出。"""
        async with self._lock:
            kernel = await self._ensure_kernel()
            self._active_calls += 1
            self._idle.clear()
        try:
            yield kernel
        finally:
            self._active_calls -= 1
            if not self._active_calls:
                self._idle.set()

    async def shutdown(self, *, permanent: bool = True) -> None:
        async with self._lock:
            if permanent:
                self._closed = True
            await self._close_kernel()
            if self._closed and memory.plugin is self.plugin:
                memory.plugin = None

    async def _invoke(
        self, component_name: str, args: Optional[Dict[str, Any]] = None, *, timeout_ms: Optional[int] = None,
    ) -> Any:
        if not global_config.a_memorix.plugin.enabled:
            return self._disabled_response(component_name)
        async with asyncio.timeout(timeout_ms / 1000 if timeout_ms is not None else None):
            async with self.use_kernel() as kernel:
                return await self._dispatch(kernel, component_name, args or {})

    async def _dispatch(self, kernel: SDKMemoryKernel, component_name: str, payload: Dict[str, Any]) -> Any:
        if component_name == "memory_chat_migration":
            from .core.runtime.services.chat_migration_service import ChatMemoryMigration

            service = ChatMemoryMigration(kernel.metadata_store)
            action = payload["action"]
            arguments = {key: value for key, value in payload.items() if key != "action"}
            if action == "snapshot":
                return await run_sync_work(service.snapshot, **arguments)
            if action == "apply":
                return await run_sync_work(service.apply, **arguments)
            if action == "restore":
                return await run_sync_work(service.restore, **arguments)
            raise ValueError("未知记忆迁移动作")

        if component_name == "search_memory":
            from .core.runtime.sdk_memory_kernel import KernelSearchRequest

            chat_id = str(payload.get("chat_id", "") or "").strip()
            shared_ids = payload.get("shared_chat_ids")
            if shared_ids is None:
                shared_ids = self.plugin.memory_scope.search_chat_ids(chat_id)
            global_memory_sharing_enabled = shared_ids is None
            search_chat_id = "" if global_memory_sharing_enabled else chat_id
            shared_chat_ids = () if global_memory_sharing_enabled else tuple(shared_ids)

            return await kernel.search_memory(
                KernelSearchRequest(
                    query=str(payload.get("query", "") or ""),
                    limit=int(payload.get("limit", 5) or 5),
                    mode=str(payload.get("mode", "search") or "search"),
                    chat_id=search_chat_id,
                    shared_chat_ids=shared_chat_ids,
                    person_id=str(payload.get("person_id", "") or ""),
                    time_start=payload.get("time_start"),
                    time_end=payload.get("time_end"),
                    respect_filter=bool(payload.get("respect_filter", True)),
                    user_id=str(payload.get("user_id", "") or "").strip(),
                    group_id=str(payload.get("group_id", "") or "").strip(),
                )
            )

        if component_name == "enqueue_feedback_task":
            return await kernel.enqueue_feedback_task(
                query_tool_id=str(payload.get("query_tool_id", "") or ""),
                session_id=str(payload.get("session_id", "") or ""),
                query_timestamp=payload.get("query_timestamp"),
                structured_content=payload.get("structured_content")
                if isinstance(payload.get("structured_content"), dict)
                else {},
            )

        if component_name in {"ingest_summary", "ingest_text"}:
            return await self._dispatch_ingest_write(kernel, component_name, payload)

        if component_name == "get_person_profile" or (
            component_name == "memory_profile_admin" and payload["action"] == "query" and payload.get("chat_id")
        ):
            from ..maisaka.scenes.factory import get_session_scene, is_group_session_id

            chat_id = payload["chat_id"]
            if component_name == "get_person_profile":
                user_id = payload["person_id"]
                person_id = get_person_id(chat_id, user_id)
            else:
                person_id = payload["person_id"]
                _, user_id = json.loads(person_id)
            # 画像摘要不能逐句拆出来源；只有全部来源可见时才能交给聊天模型。
            scope = self.plugin.memory_scope
            sources = await run_sync_work(kernel.metadata_store.query, """
                SELECT stream_id FROM person_profile_active_persons WHERE person_id=?
            """, (person_id,))
            streams = {row["stream_id"] for row in sources}
            scope.session_ids.update(streams)
            allowed = scope.search_chat_ids(chat_id)
            scene = get_session_scene(chat_id)
            if not streams or not scope.allowed(chat_id, user_id) or any(
                not scope.allowed(source, user_id)
                or (allowed is not None and source not in allowed)
                or not scene.allows_memory_from(is_group_session_id(source))
                for source in streams
            ):
                return {"success": True, "summary": ""}
            if component_name == "get_person_profile":
                return await kernel.get_person_profile(
                    person_id=person_id, chat_id=chat_id, limit=max(1, int(payload.get("limit", 10) or 10)),
                )

        if component_name == "maintain_memory":
            return await kernel.maintain_memory(
                action=str(payload.get("action", "") or ""),
                target=str(payload.get("target", "") or ""),
                hours=payload.get("hours"),
                reason=str(payload.get("reason", "") or ""),
                limit=max(1, int(payload.get("limit", 50) or 50)),
            )

        if component_name == "memory_stats":
            return await run_sync_work(kernel.memory_stats)

        if component_name == "image_memory":
            action = str(payload.get("action") or "").strip().lower()
            scoped_payload = dict(payload)
            if action in {"search", "get"} and "chat_ids" not in scoped_payload:
                chat_id = str(payload.get("chat_id") or "").strip()
                scoped_payload["chat_ids"] = self.plugin.memory_scope.search_chat_ids(chat_id)
            scoped_payload.pop("action", None)
            return await kernel.image_memory(action=action, **scoped_payload)

        if is_admin_component(component_name):
            try:
                command = parse_admin_command(component_name, payload)
            except AdminContractError as exc:
                return exc.to_response()
            result = await dispatch_admin_command(kernel, command)
            return result

        raise RuntimeError(f"不支持的 A_Memorix 调用: {component_name}")

    async def _dispatch_ingest_write(
        self, kernel: SDKMemoryKernel, component_name: str, payload: Dict[str, Any]
    ) -> Any:
        if component_name == "memory_profile_admin":
            command = parse_admin_command(component_name, payload)
            if command.action != "observe_identity":
                raise ValueError(f"不支持的启动队列身份写入操作: {command.action}")
            return await dispatch_admin_command(kernel, command)
        if component_name == "ingest_summary":
            return await kernel.ingest_summary(
                external_id=str(payload.get("external_id", "") or ""),
                chat_id=str(payload.get("chat_id", "") or ""),
                text=str(payload.get("text", "") or ""),
                participants=list(payload.get("participants") or []),
                time_start=payload.get("time_start"),
                time_end=payload.get("time_end"),
                tags=list(payload.get("tags") or []),
                metadata=payload.get("metadata") if isinstance(payload.get("metadata"), dict) else {},
                respect_filter=bool(payload.get("respect_filter", True)),
                user_id=str(payload.get("user_id", "") or "").strip(),
                group_id=str(payload.get("group_id", "") or "").strip(),
            )
        if component_name == "ingest_text":
            return await kernel.ingest_text(
                external_id=str(payload.get("external_id", "") or ""),
                source_type=str(payload.get("source_type", "") or ""),
                text=str(payload.get("text", "") or ""),
                chat_id=str(payload.get("chat_id", "") or ""),
                person_ids=list(payload.get("person_ids") or []),
                participants=list(payload.get("participants") or []),
                timestamp=payload.get("timestamp"),
                time_start=payload.get("time_start"),
                time_end=payload.get("time_end"),
                tags=list(payload.get("tags") or []),
                metadata=payload.get("metadata") if isinstance(payload.get("metadata"), dict) else {},
                entities=list(payload.get("entities") or []),
                relations=list(payload.get("relations") or []),
                respect_filter=bool(payload.get("respect_filter", True)),
                user_id=str(payload.get("user_id", "") or "").strip(),
                group_id=str(payload.get("group_id", "") or "").strip(),
            )
        if component_name == "image_memory":
            action = str(payload.get("action") or "").strip().lower()
            if action not in {"ingest", "describe"}:
                raise ValueError(f"不支持的启动队列图片写入操作: {action}")
            image_payload = dict(payload)
            image_payload.pop("action", None)
            return await kernel.image_memory(action=action, **image_payload)
        raise ValueError(f"不支持的启动队列写入类型: {component_name}")

    @staticmethod
    def _disabled_response(component_name: str) -> Dict[str, Any]:
        reason = "a_memorix_disabled"
        message = "A_Memorix 未启用，请在长期记忆配置中开启后再使用。"

        if component_name == "search_memory":
            return {
                "success": True,
                "disabled": True,
                "reason": reason,
                "summary": "",
                "hits": [],
                "filtered": False,
            }

        if component_name in {"ingest_summary", "ingest_text"}:
            return {
                "success": False,
                "disabled": True,
                "reason": reason,
                "stored_ids": [],
                "skipped_ids": [],
                "detail": reason,
            }

        if component_name == "get_person_profile":
            return {
                "success": True,
                "disabled": True,
                "reason": reason,
                "summary": "",
                "traits": [],
                "evidence": [],
            }

        if component_name == "memory_stats":
            return {
                "success": True,
                "enabled": False,
                "memory_enabled": False,
                "disabled": True,
                "reason": reason,
                "message": message,
                "paragraph_count": 0,
                "relation_count": 0,
                "episode_count": 0,
            }

        if component_name == "memory_runtime_admin":
            return {
                "success": True,
                "enabled": False,
                "memory_enabled": False,
                "disabled": True,
                "reason": reason,
                "message": message,
                "runtime_ready": False,
                "retrieval_ready": False,
                "degraded": False,
                "retrieval_mode": "disabled",
                "available_channels": [],
                "unavailable_channels": [],
                "vector_health": {"state": "disabled"},
                "embedding_degraded": False,
                "embedding_dimension": 0,
                "auto_save": False,
                "data_dir": "",
            }

        if component_name == "enqueue_feedback_task":
            return {
                "success": True,
                "queued": False,
                "disabled": True,
                "reason": reason,
            }

        return {
            "success": False,
            "enabled": False,
            "disabled": True,
            "reason": reason,
            "error": message,
        }
