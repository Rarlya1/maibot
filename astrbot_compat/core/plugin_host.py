"""AstrBot 插件资源、配置重载、模型绑定和生命周期。"""

from astrbot.api import logger
from astrbot.api.provider import Provider
from astrbot.api.star import Context, StarTools
from collections import defaultdict
from operator import attrgetter
from pathlib import Path
from typing import DefaultDict, Dict, List, Optional, Set
import asyncio
import functools
import numpy as np

from . import Handover, PageApi, PluginSettings
from .memory_scope import MemoryScope
from .memory_tools import MemoryTools
from ...src.chat.image_system import ImageManager
from ...src.chat.message_receive import ChatManager
from ...src.chat.message_receive.bot import register_chat_hook_specs
from ...src.chat.message_receive.message import SessionMessage
from ...src.common.utils.utils_learning import LearningScope
from ...src.common.utils.utils_message import MessageFilter
from ...src.config.config import global_config
from ...src.config.config import reload as reload_global_config
from ...src.config.personality_service import PersonaStyles
from ...src.emoji_system import EmojiManager
from ...src.learners import ExpressionLearner, JargonLearner
from ...src.learners.pending_learning_buffer import MAX_PENDING_LEARNING_MESSAGES, PendingLearningBuffer
from ...src.maisaka.memory.heuristic_injector import HeuristicMemoryInjector
from ...src.maisaka.reasoning_engine import Decider
from ...src.maisaka.runtime import ChatRuntime
from ...src.plugin_runtime.component_query import ComponentQueryService
from ...src.services.embedding_service import EmbeddingService
from ...src.services.expression_vector_service import ExpressionVectorService
from ...src.services.memory_flow_service import ChatSummaryWritebackService, ImageMemoryWritebackService
from ...src.services.memory_service import MemoryService
from ...src.storage import MemoryStore as FeatureStore
from ..adapters.media import image_format_of
from ..adapters.vision import describe_image, is_vlm_configured
from ..utils import PROMPT_FIELD_PREFIX, apply_overrides, field_specs, prompt_defaults
from ..utils import get_prompt


# 图片检索的候选数与相似阈值，与上游 `image_memory.candidate_limit` /
# `similarity_threshold` 的默认值一致。注入与运行时共用同一份，避免检索口径分叉。
IMAGE_CANDIDATE_LIMIT = 8
IMAGE_SIMILARITY_THRESHOLD = 0.72


class PluginHost:
    """各聊天流共用的宿主资源，状态按插件实例持有。"""

    def __init__(self, context: Context, config: dict = None):
        super().__init__(context)
        self.config = config if config is not None else {}
        self.settings = PluginSettings(self.config)
        # 会话运行时：与上游 `heartflow_manager` 同职责，按 `unified_msg_origin`
        # 缓存 `ChatRuntime`。注册表按会话号分键，本身是全插件共享的单一容器，
        # 因此各 runtime 共用同一个实例，而不是各持一份。
        self.runtimes: dict[str, ChatRuntime] = {}
        self._followups: set[asyncio.Task] = set()
        self.data_dir = Path(StarTools.get_data_dir("maibot"))
        self.data_dir.mkdir(parents=True, exist_ok=True)
        # 表达/黑话/表情包库。历史上它曾由 astrbot_plugin_maibot_features 写入
        # 同目录下的 maibot.sqlite3，合并后统一改为本插件数据目录下的
        # features.db；库里 emojis.path 存的是绝对路径，因此库与 emojis/ 目录
        # 必须同处一个数据目录，不能拆开。
        self.feature_data_dir = self.data_dir
        feature_db = self.feature_data_dir / "features.db"
        legacy_feature_db = self.feature_data_dir / "features.sqlite3"
        if not feature_db.exists() and legacy_feature_db.exists():
            # 早期版本用 .sqlite3 后缀，与其他库的 .db 不一致；改名保留原数据。
            legacy_feature_db.replace(feature_db)
        self.feature_store = FeatureStore(feature_db)
        self.component_query_service = ComponentQueryService()
        register_chat_hook_specs(self.feature_store.hooks)
        self.chat_manager = ChatManager()
        self.expression_vector_service: Optional[ExpressionVectorService] = None
        self.memory_service = MemoryService(self)
        self.memory_flow = ChatSummaryWritebackService(self.memory_service)
        # 表达与黑话各自一条素材缓冲：上游是两个独立 learner，各自攒够
        # 自己的阈值就学，共用一个缓冲会把两边的阈值混成「取最大值」。
        new_buffer = functools.partial(PendingLearningBuffer, attrgetter("message_id"))
        self._expression_buffer: DefaultDict[str, PendingLearningBuffer[SessionMessage]] = defaultdict(new_buffer)
        self._jargon_buffer: DefaultDict[str, PendingLearningBuffer[SessionMessage]] = defaultdict(new_buffer)
        self._frequency_buffer: DefaultDict[str, PendingLearningBuffer[SessionMessage]] = defaultdict(new_buffer)
        self._learn_tasks: dict[str, asyncio.Task] = {}
        # 学习任务并发上限：每个会话各有一个任务，同时跑太多个会让模型
        # 请求互相排队，这里统一限流。
        self._learn_limit = 2
        self._learn_semaphore = asyncio.Semaphore(self._learn_limit)
        self._emoji_tasks: set[asyncio.Task] = set()
        self._image_tasks: Set[asyncio.Task] = set()
        self.emoji_manager: Optional[EmojiManager] = None
        self.image_writeback = ImageMemoryWritebackService(self.memory_service)
        # 正在执行的事件处理器。terminate 时先取消并等它们退出,再关闭
        # sqlite 连接,否则重载后旧实例的在途处理器会撞上已关闭的数据库。
        self._inflight_handlers: set[asyncio.Task] = set()
        self._emoji_maintenance_task: asyncio.Task | None = None
        self._emoji_cleanup_task: asyncio.Task | None = None
        self._image_cleanup_task: asyncio.Task | None = None
        # 交接对象在 `reload_settings()` 之后构造（它要取场景层的引用频率），
        # 先占位，让 `reload_settings()` 能在热重载时把引用开关同步过去。
        self.handover: Handover | None = None
        self.reload_settings()
        self.handover = Handover(
            context,
            cache_forced_quote=bool(
                self.settings.get("features_cache_forced_quote", True)
            ),
        )
        self.memory_tools = MemoryTools(self)
        self.memory_tools.register()
        PageApi(self).register_routes()

    def reload_settings(self) -> None:
        """按当前配置重建运行期状态。

        设置页保存后调用，使新值立即生效，不必重载插件。配置本身由
        `src.config.config.reload()` 灌进 `global_config`，各取值处直接读它；
        这里只重建「有状态对象」——规则集、分割器、learner 与 `Decider`。
        """
        get = self.settings.get
        # 配置映射：把插件配置灌进 `src.config.config.global_config`，场景层与
        # `ChatConfigUtils` 从那里按上游的点分路径读取。必须最先执行，
        # `reload()` 只重建字段，热重载后立即生效。
        reload_global_config(self.settings.snapshot_values())
        for settings in (global_config.expression, global_config.jargon):
            settings.min_messages = min(MAX_PENDING_LEARNING_MESSAGES, max(1, settings.min_messages))
        # 提示词覆盖先灌入：`utils.get_prompt()` 是各调用点唯一的取值入口，
        # 覆盖表放在 `utils/context.py` 而不是逐处传参，避免每个调用点各存一份。
        apply_overrides(
            {
                key: get(key, "")
                for key in (
                    f"{PROMPT_FIELD_PREFIX}{name}" for name in prompt_defaults()
                )
            }
        )
        # 规则集要先建，后面的会话策略、过滤器、人格分层都依赖它。
        self.feature_config = {
            key: get(key, meta.get("default"))
            for key, meta in field_specs().items()
            if key.startswith("features_")
        }
        # 关闭防抖立即唤醒等待者；调整档位或上限不丢弃正在收集的批次。
        for runtime in self.runtimes.values():
            if runtime.scene.debounce_mode == "off":
                runtime._fixed_message_debouncer.consume()
        # 已在排队的任务继续使用原有信号量，不打断进行中的调用。
        if self._learn_limit != global_config.expression.max_expression_learner:
            self._learn_limit = global_config.expression.max_expression_learner
            self._learn_semaphore = asyncio.Semaphore(self._learn_limit)
        # 以下规则集都按「会话/消息」生效，整体重建，不做增量更新。
        self.message_filter = MessageFilter(self.feature_config)
        self.persona_styles = PersonaStyles(self.feature_config)
        self.learning_scope = LearningScope(self.feature_config)
        # 名单变更也要作用于等待学习的素材，不能把禁学消息作为邻近证据送出。
        excluded = {(user.platform, user.user_id) for user in global_config.expression.learning_blacklist}
        if excluded:
            for buffers in (self._expression_buffer, self._jargon_buffer, self._frequency_buffer):
                for session_id, buffer in buffers.items():
                    removed = [
                        message for message in buffer.snapshot()
                        if (message.platform, message.sender_id) in excluded
                        or self.learning_scope.blacklisted(session_id, message.sender_id)
                    ]
                    if removed:
                        buffer.discard(removed)

        self.memory_config = {
            key: get(key, meta.get("default"))
            for key, meta in field_specs().items()
            if key.startswith("memory_")
        }
        self.memory_scope = MemoryScope(self.memory_config)
        self.embedding_service = EmbeddingService(self.context, self.memory_config["memory_embedding_provider_ids"])
        # 图片记忆的运行判据，对齐上游 `is_image_memory_enabled()`：文本记忆开着，
        # 且宿主配了嵌入模型。上游还要求自己的 `image_memory.enabled` 开关，
        # 本插件不新增这一项——插件设置页没有单独的图片记忆开关，长期记忆关掉
        # 时图片认知也不该单独跑。
        self.image_memory_enabled = bool(
            global_config.a_memorix.plugin.enabled
            and self._embedding_provider() is not None
        )
        self.heuristic_memory = HeuristicMemoryInjector(self.memory_service)
        self.memory_service.configure(
            candidate_limit=IMAGE_CANDIDATE_LIMIT,
            similarity_threshold=IMAGE_SIMILARITY_THRESHOLD,
        )
        if self.expression_vector_service is None:
            self.expression_vector_service = ExpressionVectorService(self.feature_store, self.embedding_service)
        else:
            self.expression_vector_service.start(self.embedding_service)
        self.expression_learner = ExpressionLearner(
            self.feature_store,
            self._learn_complete,
            self.expression_vector_service,
        )
        self.jargon_learner = JargonLearner(self.feature_store, self._learn_complete)
        if self.emoji_manager is None:
            self.emoji_manager = EmojiManager(
                self.feature_store,
                self.feature_data_dir / "emojis",
                # 满额时让模型对比候选与新表情、决定顶掉哪一张。
                complete=self._learn_complete,
                complete_ready=self._replacement_model_ready,
                # 语义匹配复用长期记忆的嵌入通道。
                embed=self._memory_embed,
            )
        self.emoji_manager.reload_runtime_config(
            embed_model=self._embedding_model_name(),
            describer=self._vision_complete if is_vlm_configured(self.context, global_config.provider.vision_provider_id) else None,
        )
        if getattr(self, "memory_tools", None) is not None:
            self.memory_tools.refresh()

        self.decider = Decider(
            context=self.context,
            persona_styles=self.persona_styles,
            steering=global_config.chat.reply_timing.planner_message_steering,
            plugin=self,
            image_memory_enabled=self.image_memory_enabled,
            profile_enabled=global_config.memory_tuning.agent_tools_enabled
            and global_config.a_memorix.person_profile.enabled,
        )
        # 供 prepare_entry / process_image_message 使用的配置视图
        visual = global_config.visual
        provider = global_config.provider
        # 图片管理器与其余有状态对象一样，在这里构造一次、保存设置后重建；
        # 上游 `image_manager` 也是进程级单例，不该每条图片消息 new 一个。
        self.image_manager = self._build_image_manager(provider, visual)
        self._run_settings = {
            "image_manager": self.image_manager,
            "emoji_manager": self.emoji_manager if global_config.emoji.steal_emoji else None,
            "image_quality": visual.image_quality,
            "image_wait_timeout": visual.wait_image_recognize_max_time,
        }
        # 交接对象在 `__init__` 里于本方法之后构造，首次调用时还不存在；
        # 保存设置后只更新开关，不重建对象——它持有的事件态与计数器都是无状态的。
        if self.handover is not None:
            self.handover.cache_forced_quote = bool(
                get("features_cache_forced_quote", True)
            )

    def _build_image_manager(self, provider, visual) -> ImageManager:
        """按当前配置构造图片管理器。

        与其余有状态对象一致：`reload_settings()` 建一次、保存设置后重建，而不是
        每条消息 new 一个。视觉模型的 provider、提示词与画质都在这里定下，配置改动
        经 `reload_settings()` 立即生效。
        """
        provider_id = str(provider.vision_provider_id or "").strip()
        # 对齐上游 `ImageManager._generate_image_description()`：图片描述提示词取自
        # `image_description` 提示词模板，而不是单独的配置项。
        prompt = get_prompt("image_description").strip()
        quality = str(visual.image_quality or "normal")

        async def _describe(
            prompt_text: str, image_bytes: bytes, image_format: str
        ) -> str:
            return await describe_image(
                self.context,
                provider_id,
                prompt_text,
                image_bytes,
                image_format,
                quality=quality,
            )

        return ImageManager(
            prompt_of=lambda: prompt,
            describe=_describe,
            vlm_ready=lambda: is_vlm_configured(self.context, provider_id),
            sync_description=(
                self._sync_image_description if self.image_memory_enabled else None
            ),
        )

    def track_image_task(self, session_id: str, task: asyncio.Task) -> None:
        """统一跟踪收发图片的历史回填任务，后台任务异常只记录一次。"""
        self._image_tasks.add(task)

        def done(finished: asyncio.Task) -> None:
            self._image_tasks.discard(finished)
            if not finished.cancelled() and (error := finished.exception()):
                logger.warning(f"[MaiBot] 回填图片历史失败: {error} session={session_id}")

        task.add_done_callback(done)

    async def _sync_image_description(self, content_hash: str, text: str) -> None:
        """把后台生成的图片描述补写进图片记忆。

        对应上游 `ImageManager` 在描述构建完成后调用的 `describe`：入口写记忆
        时描述通常还没生成，那一份落进待补队列；描述就绪后从这里补写，待补的
        观察记录随之绑定到图片资产上。
        """
        result = await self.memory_service.image_memory(
            action="describe",
            content_hash=content_hash,
            text=text,
        )
        if not result.get("success"):
            raise RuntimeError(str(result.get("error") or "图片描述同步失败"))

    async def _memory_persona_prompt(self) -> str:
        """按 `memory_persona_id` 解析记忆语境人格，留空时不注入。

        与 planner 的人格解析分开：planner 用会话默认人格，记忆是一份跨会话
        的资料，语境人格应当稳定，因此不跟随会话漂移。
        """
        if not global_config.memory_tuning.persona_id:
            return ""
        try:
            persona = self.context.persona_manager.get_persona_v3_by_id(
                global_config.memory_tuning.persona_id
            )
        except Exception as e:
            logger.warning(f"[MaiBot] 解析记忆语境人格失败: {e}")
            return ""
        return str((persona or {}).get("prompt") or "")

    def _provider(self, provider_id: str):
        """按 ID 取模型；留空时取会话默认模型。"""
        if provider_id:
            provider = self.context.get_provider_by_id(provider_id)
        else:
            provider = self.context.get_using_provider()
        return provider if isinstance(provider, Provider) else None

    def _replacement_model_ready(self) -> bool:
        """表情包替换决策用的模型是否可用。

        与 `_learn_complete()` 的口径完全一致（learn 优先、回落 planner、再回落
        会话默认模型），只是不真的发请求。provider 被删掉或改名后 `_provider()`
        返回 None，此时没必要让每张候选表情各失败一次。
        """
        provider = self._provider(
            global_config.provider.learn_provider_id
            or global_config.provider.planner_provider_id
        )
        if provider is not None:
            return True
        logger.warning(
            "[MaiBot] 表情包替换决策模型不可用: "
            f"learn={global_config.provider.learn_provider_id or '(空)'}, "
            f"planner={global_config.provider.planner_provider_id or '(空)'}"
        )
        return False

    async def _learn_complete(
        self, prompt: str, *, system_prompt: Optional[str] = None, contexts: Optional[List[Dict[str, str]]] = None,
    ) -> str:
        provider = self._provider(
            global_config.provider.learn_provider_id
            or global_config.provider.planner_provider_id
        )
        if provider is None:
            return ""
        try:
            response = await provider.text_chat(prompt=prompt, system_prompt=system_prompt, contexts=contexts)
        except Exception as e:
            logger.warning(f"[MaiBot] 学习模型调用失败: {e}")
            return ""
        return response.completion_text or ""

    async def _vision_complete(self, path: str, prompt: str) -> str:
        """把一张表情图交给视觉模型，返回模型的原始回复。

        走 `describe_image()` 而不是直接 `text_chat()`：后者只把 `file://路径`
        丢给模型，动图要么被 provider 拒绝、要么只剩首帧，模型既看不到动作也
        不知道自己在看动画。`describe_image()` 会先过 `prepare_request_images()`
        ——把多帧均匀抽帧拼成 3x3 拼图，并在消息里附上「这是动图，帧按阅读顺序
        拼接，请当作动画描述」的 `<system_notice>`。
        """
        provider_id = global_config.provider.vision_provider_id
        try:
            payload = Path(path).read_bytes()
        except OSError as e:
            logger.warning(f"[MaiBot] 读取表情图片失败: {e}")
            return ""
        if not payload:
            return ""
        try:
            return await describe_image(
                self.context,
                provider_id,
                prompt,
                payload,
                await asyncio.to_thread(image_format_of, payload),
                quality=str(global_config.visual.image_quality or "normal"),
            )
        except Exception as e:
            logger.warning(f"[MaiBot] 图片识别失败: {e}")
            return ""

    def _embedding_provider(self):
        """冷启动时 Provider 晚于插件加载；未配置时保留纯文本检索。"""
        if not self.context.get_all_embedding_providers():
            return None
        return self.embedding_service.candidates()[0]

    def _embedding_model_name(self) -> str:
        """当前嵌入模型的名字，作为向量空间的标识。"""
        provider = self._embedding_provider()
        if provider is None:
            return ""
        return self.embedding_service.model_name(provider)

    async def _memory_embed(self, text: str):
        if self._embedding_provider() is None:
            return None
        vectors = await self.embedding_service.get_embeddings([text])
        return np.asarray(vectors[0], dtype=np.float32)

    def runtime_of(self, session_id: str) -> ChatRuntime:
        """取会话运行时，没有则创建。

        对齐上游 `heartflow_manager.get_or_create_heartflow_chat()`：会话状态
        随第一条消息建立并长期存在，不做空闲回收——回收会让锁、批次与连续
        等待计数在下次对话时凭空重置。
        """
        runtime = self.runtimes.get(session_id)
        if runtime is None:
            runtime = ChatRuntime(self, session_id)
            self.runtimes[session_id] = runtime
        return runtime

    async def initialize(self):
        """冷启动时插件先于 Provider 和平台加载，等 on_astrbot_loaded 再启动后台任务。

        单独启用或重载插件时，平台已完成初始化，宿主不会重新派发启动事件。
        """
        # 对齐上游 `ImageManager.__init__()`：历史图片记录上误写入的表情注册
        # 字段只需在启动时对齐一次。
        try:
            await asyncio.to_thread(self.image_manager.cleanup_legacy_image_registration_records)
        except Exception as e:
            logger.warning(f"[MaiBot] 清理图片注册字段失败: {e}")
        if self.context.platform_manager.platform_insts:
            await self.on_astrbot_loaded()

    async def terminate(self):
        # 事件处理器由核心按消息触发,不受本插件跟踪。重载时它们仍在跑,
        # 若直接关闭 sqlite 连接,旧实例会抛 "Cannot operate on a closed
        # database"。先取消并等它们退出,再释放连接。
        inflight = [task for task in self._inflight_handlers if not task.done()]
        for task in inflight:
            task.cancel()
        if inflight:
            await asyncio.gather(*inflight, return_exceptions=True)
        tasks = list(self._learn_tasks.values()) + list(self._emoji_tasks)
        tasks += list(self._followups) + list(self._image_tasks)
        for task in (self._emoji_maintenance_task, self._emoji_cleanup_task, self._image_cleanup_task):
            if task is not None:
                tasks.append(task)
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        await self.chat_manager.shutdown()
        await self.expression_vector_service.stop()
        self.memory_tools.unregister()
        # 图片描述的后台构建与派生的记忆同步都在管理器里，先等它们收尾再关库。
        await self.image_writeback.shutdown()
        await self.emoji_manager.shutdown()
        await self.image_manager.shutdown()
        self.feature_store.close()
        await self.memory_flow.shutdown()
        await self.memory_service.shutdown()
