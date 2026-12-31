"""对齐上游 `src/chat/image_system/image_manager.py`：图片描述的持久化与生成。

与上游的差异在文件归属：上游把图片复制到自己的 `data/images/`，插件改为直接
引用宿主 `data/temp` 里的缓存文件（记录只存文件名），不再占用第二份磁盘。描述
仍按 sha256 缓存在 `images` 表（`image_type=IMAGE`），命中则不再调用模型。

此外还有两处宿主形态带来的差异：

- 视觉模型：上游用 `LLMServiceClient(task_name="vlm")` 从模型配置里挑任务，
  AstrBot 由用户显式指定 provider，因此由 `astrbot_compat.adapters.vision`
  注入「是否可用」与「要描述」两个回调，构造时传入。
- 图片记忆同步与 MaiSaka 追踪：上游在描述完成后会同步到 A_Memorix 并通知
  聊天记录刷新。插件通过回调同步图片记忆，Planner 读取历史时按哈希刷新描述。

元信息仍进 `images` 表；`full_path` 记宿主缓存的文件名（`media_image_*`），
解析时以宿主的 temp 目录为基准，见 `common/utils/image_path.py`。
"""

from datetime import datetime
from pathlib import Path
from sqlmodel import select
from typing import Awaitable, Callable, Dict, Optional, Set
import asyncio
import hashlib

from ...common.data_models.image_data_model import MaiImage
from ...common.database.database import get_db_session
from ...common.database.database_model import Images, ImageType
from ...common.logger import get_logger
from ...common.paths import get_instance_root
from ...common.utils.image_path import serialize_stored_image_path

logger = get_logger("image")

PROJECT_ROOT = get_instance_root()
# 历史遗留的图片副本目录。新版本不再往这里写（原图直接引用宿主 `data/temp`），
# 保留常量只为让缓存清理任务把旧副本清完。
IMAGE_DIR = PROJECT_ROOT / "images"


class ImageManager:
    """图片描述管理器。

    `describe` 与 `vlm_ready` 由兼容层注入：前者拿 (prompt, image_bytes, image_format)
    返回描述文本，后者判断视觉模型当前是否可用。二者都为 None 时
    只做落盘与缓存读取，不调用模型。

    `sync_description` 同样由兼容层注入，签名是 (content_hash, description)。
    描述由后台任务生成，生成完成时要把它补写进图片记忆，而记忆运行时在插件
    那边，`src/` 不能反向依赖，因此走回调。
    """

    def __init__(
        self,
        *,
        prompt_of: Callable[[], str],
        describe: Optional[Callable] = None,
        vlm_ready: Optional[Callable[[], bool]] = None,
        sync_description: Optional[Callable[[str, str], Awaitable[None]]] = None,
    ) -> None:
        self._prompt_of = prompt_of
        self._describe = describe
        self._vlm_ready = vlm_ready
        self._sync_description = sync_description
        self._pending_description_tasks: Dict[str, asyncio.Task[None]] = {}
        self._description_sync_tasks: Set[asyncio.Task[None]] = set()
        logger.info("图片管理器初始化完成")

    async def shutdown(self) -> None:
        """等待描述构建及其派生的记忆同步完成。

        构建完成的回调负责派发同步任务，因此先让回调跑过一轮再收集。
        """
        builds = list(self._pending_description_tasks.values())
        if builds:
            await asyncio.gather(*builds, return_exceptions=True)
        await asyncio.sleep(0)
        if self._description_sync_tasks:
            await asyncio.gather(*list(self._description_sync_tasks))

    def _is_vlm_task_configured(self) -> bool:
        return bool(self._vlm_ready and self._vlm_ready())

    @staticmethod
    def _get_image_record(image_hash: str) -> Optional[Images]:
        """根据哈希获取图片记录。"""
        with get_db_session() as session:
            statement = select(Images).filter_by(image_hash=image_hash, image_type=ImageType.IMAGE).limit(1)
            record = session.exec(statement).first()
            if record is not None:
                # 返回会话外使用的只读记录，避免在会话关闭后触发属性刷新。
                session.expunge(record)
            return record

    @classmethod
    def get_cached_image_description(cls, image_hash: str) -> str:
        """读取已完成的 VLM 描述，不触发新的模型调用。"""

        record = cls._get_image_record(image_hash.strip())
        if record is None or not record.vlm_processed:
            return ""
        return str(record.description or "").strip()

    def _normalize_image_registration_fields(self, record: Images) -> bool:
        """Normalize accidental emoji registration fields on image records."""
        if record.image_type != ImageType.IMAGE:
            return False
        if not record.is_registered and record.register_time is None:
            return False

        record.is_registered = False
        record.register_time = None
        return True

    async def get_image_description(
        self,
        *,
        image_hash: Optional[str] = None,
        image_bytes: Optional[bytes] = None,
        source_path: Optional[Path] = None,
        wait_for_build: bool = True,
    ) -> str:
        """
        获取图片描述的封装方法

        提供图片字节时先确保文件已保存，再复用数据库中的描述。

        如果不存在，则**保存图片**并**生成描述**后返回

        Args:
            image_hash (Optional[str]): 图片的哈希值，与图片字节同时提供时必须匹配
            image_bytes (Optional[bytes]): 图片的字节数据，用于保存或恢复文件，并在缺少描述时生成描述
            source_path: 宿主缓存文件路径，提供图片字节时必填。
            wait_for_build (bool): 未命中缓存时是否同步等待描述构建完成
        Returns:
            return (str): 图片描述，未生成描述时返回空字符串
        Raises:
            ValueError: 如果未提供有效的图片哈希值或图片字节数据
            Exception: 在查询数据库、保存图片或生成描述过程中发生的其他异常
        """
        # 描述可以比缓存文件保留更久，命中描述不能跳过文件恢复。
        # 保存失败必须上抛，调用方才能保留原始字节，避免误认为图片已持久化。
        if not image_bytes:
            if not image_hash:
                raise ValueError("必须提供图片哈希值或图片字节数据")
            return self.get_cached_image_description(image_hash)
        if source_path is None:
            raise ValueError("提供图片字节时必须给出来源文件路径")
        if image_hash and image_hash != hashlib.sha256(image_bytes).hexdigest():
            raise ValueError("图片哈希值与图片字节数据不一致")
        saved_image = await self.ensure_image_saved(image_bytes, source_path)
        hash_str = saved_image.file_hash
        if saved_image.vlm_processed and saved_image.description:
            return saved_image.description

        if not self._is_vlm_task_configured():
            logger.info("未配置 VLM 模型，跳过图片识别")
            return ""
        if not wait_for_build:
            self._schedule_description_build(
                hash_str, image_bytes, source_path, saved_image=saved_image
            )
            return ""
        logger.info(f"图片描述未找到，哈希值: {hash_str}，准备生成新描述")
        image = await self.build_image_description(
            image_bytes, source_path, saved_image=saved_image
        )
        return image.description

    async def await_description(self, image_hash: str) -> str:
        """等一张图片的后台描述构建结束，返回缓存里的描述。

        `get_image_description(wait_for_build=False)` 只登记并转后台构建，调用方
        拿不到描述。需要描述才能继续的地方（引用图片、bot 已发言的图片）先走那次
        调用登记，再用本方法等结果——同一张图不会因此重复调用 VLM。
        """
        task = self._pending_description_tasks.get(image_hash)
        if task is not None:
            await asyncio.gather(task, return_exceptions=True)
        return self.get_cached_image_description(image_hash)

    def _schedule_description_build(
        self,
        image_hash: str,
        image_bytes: bytes,
        source_path: Path,
        *,
        saved_image: Optional[MaiImage] = None,
    ) -> None:
        """调度图片描述后台构建任务。

        Args:
            image_hash: 图片哈希值。
            image_bytes: 图片字节数据。
            source_path: 宿主已有的图片缓存文件。
            saved_image: 已保存的图片对象，避免后台任务重复执行保存流程。
        """
        if not self._is_vlm_task_configured():
            logger.info("未配置 VLM 模型，跳过图片后台识别任务")
            return

        if image_hash in self._pending_description_tasks:
            return

        task = asyncio.create_task(
            self._build_description_in_background(image_hash, image_bytes, source_path, saved_image=saved_image)
        )
        self._pending_description_tasks[image_hash] = task
        task.add_done_callback(lambda finished_task: self._finalize_description_build(image_hash, finished_task))

    async def _build_description_in_background(
        self,
        image_hash: str,
        image_bytes: bytes,
        source_path: Path,
        *,
        saved_image: Optional[MaiImage] = None,
    ) -> None:
        """在后台构建并缓存图片描述。

        Args:
            image_hash: 图片哈希值。
            image_bytes: 图片字节数据。
            source_path: 宿主已有的图片缓存文件。
            saved_image: 已保存的图片对象，避免重复查询和更新访问计数。
        """
        try:
            logger.debug(f"图片描述后台构建已开始，哈希值: {image_hash}")
            await self.build_image_description(image_bytes, source_path, saved_image=saved_image)
            logger.debug(f"图片描述后台构建完成，哈希值: {image_hash}")
        except Exception as exc:
            logger.warning(f"图片描述后台构建失败，哈希值: {image_hash}，错误: {exc}")

    def _finalize_description_build(self, image_hash: str, task: asyncio.Task[None]) -> None:
        """回收图片描述后台构建任务。

        Args:
            image_hash: 图片哈希值。
            task: 已完成的后台任务。
        """
        self._pending_description_tasks.pop(image_hash, None)
        if task.cancelled():
            return
        try:
            task.result()
        except Exception as exc:
            logger.debug(f"图片描述后台任务结束时捕获异常，哈希值: {image_hash}，错误: {exc}")
            return

        async def sync_description_to_memory() -> None:
            try:
                record = self._get_image_record(image_hash)
                if record is None or not record.description:
                    return
                await self._sync_description(image_hash, f"[图片：{record.description}]")
            except Exception as exc:
                logger.warning(f"同步图片描述到记忆失败，哈希值: {image_hash}，错误: {exc}")

        if self._sync_description is not None:
            sync_task = asyncio.create_task(
                sync_description_to_memory(), name=f"A_Memorix.image_description.{image_hash[:12]}"
            )
            self._description_sync_tasks.add(sync_task)
            sync_task.add_done_callback(self._description_sync_tasks.discard)

    def update_image_description(self, image: MaiImage) -> bool:
        """
        更新图片描述

        Args:
            image (MaiImage): 包含新描述的图片对象，必须包含有效的 file_hash 和 full_path
        Returns:
            return (bool): 更新成功返回 True，失败返回 False
        """
        with get_db_session() as session:
            statement = select(Images).filter_by(image_hash=image.file_hash, image_type=ImageType.IMAGE).limit(1)
            record = session.exec(statement).first()
            if not record:
                logger.error(f"未找到哈希值为 {image.file_hash} 的图片记录，无法更新描述")
                return False
            self._normalize_image_registration_fields(record)
            record.description = image.description
            record.last_used_time = datetime.now()
            record.vlm_processed = image.vlm_processed
            session.add(record)
            logger.info(f"理解图片: {image.description}")
        return True

    async def ensure_image_saved(self, image_bytes: bytes, source_path: Path) -> MaiImage:
        """登记图片记录，文件指向宿主已有的缓存文件，不复制副本。

        AstrBot 把收到的媒体统一落在 `data/temp`（`media_image_*`），本插件再
        存一份副本只会重复占用磁盘，因此 `full_path` 直接记宿主那支文件名。
        temp 由宿主的 `TempDirCleaner` 按总量淘汰，文件被清掉时记录会标
        `no_file_flag`，描述缓存仍然有效——真正有价值的是描述，原图宿主本就有。
        """
        hash_str = hashlib.sha256(image_bytes).hexdigest()

        with get_db_session() as session:
            statement = select(Images).filter_by(image_hash=hash_str, image_type=ImageType.IMAGE).limit(1)
            if record := session.exec(statement).first():
                self._normalize_image_registration_fields(record)
                if not record.no_file_flag:
                    logger.info(f"图片已存在于数据库中，哈希值: {hash_str}")
                    record.last_used_time = datetime.now()
                    record.query_count += 1
                    record.full_path = serialize_stored_image_path(source_path)
                    session.add(record)
                    session.flush()
                    return MaiImage.from_db_instance(record)
                logger.info(f"图片记录存在但文件已失效，重新登记宿主文件: {hash_str}")

        logger.debug(f"图片记录不存在，登记宿主缓存文件: {hash_str}")
        mai_image = MaiImage(full_path=source_path, image_bytes=image_bytes)
        if not await mai_image.calculate_hash_format():
            raise ValueError(f"无法识别图片格式: {hash_str}")
        if not self._upsert_saved_image_record(mai_image):
            raise RuntimeError(f"保存图片记录到数据库失败: {hash_str}")
        return mai_image

    def _upsert_saved_image_record(self, image: MaiImage) -> bool:
        """保存图片记录，或在文件被清理后恢复同 hash 记录的文件状态。"""
        with get_db_session() as session:
            statement = select(Images).filter_by(image_hash=image.file_hash, image_type=ImageType.IMAGE).limit(1)
            record = session.exec(statement).first()
            if record is None:
                record = image.to_db_instance()
                record.is_registered = False
                record.register_time = None
                record.query_count = 0
            else:
                self._normalize_image_registration_fields(record)
                image.description = record.description
                image.vlm_processed = record.vlm_processed
                record.full_path = serialize_stored_image_path(image.full_path)

            record.no_file_flag = False
            record.last_used_time = datetime.now()
            session.add(record)
            session.flush()
            logger.info(f"保存图片: ID: {record.id}，路径: {record.full_path}")
        return True

    async def build_image_description(
        self,
        image_bytes: bytes,
        source_path: Path,
        *,
        saved_image: Optional[MaiImage] = None,
    ) -> MaiImage:
        """在图片已登记的前提下生成或补齐图片描述。"""
        mai_image = saved_image or await self.ensure_image_saved(image_bytes, source_path)
        if mai_image.vlm_processed and mai_image.description:
            return mai_image
        if not self._is_vlm_task_configured():
            logger.info(f"未配置 VLM 模型，跳过图片识别: {mai_image.file_hash}")
            return mai_image

        # 宿主缓存文件的扩展名不代表实际格式。仅从库恢复、还要送识图的图片需要重新检查字节。
        if mai_image.image_bytes is None:
            mai_image.image_format = await asyncio.to_thread(mai_image.get_image_format, image_bytes)
        desc = await self._generate_image_description(image_bytes, mai_image.image_format)
        mai_image.description = desc
        mai_image.vlm_processed = True
        if not self.update_image_description(mai_image):
            raise RuntimeError(f"更新图片描述失败: {mai_image.file_hash}")
        return mai_image

    def cleanup_legacy_image_registration_records(self) -> None:
        """清掉历史图片记录上误写入的表情注册字段。

        对应上游 `ImageManager.__init__()` 里的同名调用:上游管理器是进程级单例,
        构造时扫一遍全表。插件同样只在初始化时扫一次——放在 `PluginHost.initialize()`
        里调用,不放进 `__init__`,免得每次保存设置重建管理器都全表扫一遍。
        """
        fixed_counter = 0
        with get_db_session() as session:
            statement = select(Images).filter_by(image_type=ImageType.IMAGE)
            for record in session.exec(statement).yield_per(100):
                if not self._normalize_image_registration_fields(record):
                    continue
                session.add(record)
                fixed_counter += 1

        if fixed_counter:
            logger.info(f"清理了 {fixed_counter} 条图片记录上误写的注册状态")

    async def _generate_image_description(self, image_bytes: bytes, image_format: str) -> str:
        """让视觉模型描述图片。"""
        description = await self._describe(
            self._prompt_of(), image_bytes, image_format
        )
        if not description:
            logger.warning("VLM未能生成图片描述")
        return description or ""


__all__ = ["IMAGE_DIR", "ImageManager"]
