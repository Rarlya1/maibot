from collections import deque
from pathlib import Path
from typing import Any, Awaitable, Callable, Deque, Dict, List, Literal, Optional, Set, Tuple
from weakref import WeakValueDictionary
import asyncio
import hashlib
import numpy as np
import random
import re
import time

from ..common.async_work import run_sync_work
from ..common.data_models.image_data_model import MaiEmoji
from ..common.llm_json import parse_llm_json
from ..common.logger import get_logger
from ..common.prompt_i18n import load_prompt
from ..config.config import global_config
from ..storage import MemoryStore
from .emoji_cache_cleanup import _CACHE_EMOJI_EXTENSIONS
from .semantic_match import RECENT_EMOJI_WINDOW, EmojiTags, schedule_emoji_index

logger = get_logger("emoji")

EmojiRegisterStatus = Literal["registered", "skipped", "failed"]
MAX_EMOJI_FOR_PROMPT = 20  # 最大允许的表情包描述数量于图片替换的 prompt 中
BYTES_PER_MIB = 1024 * 1024


def _normalize_emoji_tag_text(raw_values: Any) -> list[str]:
    """将文本或标签列表转为去重的情绪标签列表，对齐上游 `_normalize_emoji_tag_text()`。"""
    if isinstance(raw_values, str):
        if not raw_values:
            return []
        parts = re.split(r"[,，、;；\r\n\t]+", raw_values.strip())
        normalized_tags = [str(part).strip() for part in parts if str(part).strip()]
    elif isinstance(raw_values, list):
        normalized_tags = []
        for value in raw_values:
            normalized_tags.extend(_normalize_emoji_tag_text(value))
    else:
        return []

    deduped_tags: list[str] = []
    seen: set[str] = set()
    for tag in normalized_tags:
        normalized_tag = tag.strip()
        if not normalized_tag:
            continue
        lowered = normalized_tag.lower()
        if lowered in seen:
            continue
        seen.add(lowered)
        deduped_tags.append(normalized_tag)
    return deduped_tags


def _is_known_emoji_maintenance_record(record: dict) -> bool:
    """判断维护扫描是否应把数据库记录对应文件视为已处理，对齐上游 `_is_known_emoji_maintenance_record()`。"""
    return bool(record.get("registered") or record.get("is_banned") or record.get("vlm_processed"))


def _parse_tags(text: str) -> Tuple[bool, List[str], List[str]]:
    """从模型输出里取判定结果与两组标签。"""
    data = parse_llm_json(text)
    if not isinstance(data, dict) or not isinstance(data.get("is_emoji"), bool):
        raise ValueError("表情判定缺少布尔字段 is_emoji")
    if not data["is_emoji"]:
        return False, [], []
    tags = EmojiTags.model_validate(data)
    return True, tags.emotion_tags, tags.content_tags


def _get_max_collected_emoji_bytes() -> int:
    """获取收集表情包的最大字节数；配置为 0 时不限制。"""

    max_size_mb = float(global_config.emoji.max_emoji_size_mb)
    if max_size_mb <= 0:
        return 0
    return int(max_size_mb * BYTES_PER_MIB)


def _is_collected_emoji_size_allowed(size_bytes: int) -> bool:
    """判断待收集表情包是否超过配置的大小上限。"""

    max_size_bytes = _get_max_collected_emoji_bytes()
    return max_size_bytes <= 0 or size_bytes <= max_size_bytes


class EmojiManager:
    """
    表情包管理器
    """

    def __init__(
        self,
        store: MemoryStore,
        emoji_dir: Path,
        describer: Optional[Callable[[str, str], Awaitable[str]]] = None,
        complete: Optional[Callable[[str], Awaitable[str]]] = None,
        max_reg: int = 64,
        do_replace: bool = True,
        auto_register: bool = True,
        content_filtration: bool = False,
        embed: Optional[Callable[[str], Awaitable[Optional[np.ndarray]]]] = None,
        embed_model: str = "",
        nickname: str = "Bot",
        complete_ready: Optional[Callable[[], bool]] = None,
    ) -> None:
        self.store = store
        self.emoji_dir = emoji_dir
        self.emoji_dir.mkdir(parents=True, exist_ok=True)
        self.describer = describer
        # 替换决策用的文本补全:上游 `replace_an_emoji_by_llm()` 让模型对比
        # 候选与新表情的描述,决定取消注册哪一张。模型不可用时不腾出注册位。
        self.complete = complete
        self.max_reg = max(1, max_reg)
        self.do_replace = do_replace
        # 对应上游 `emoji.steal_emoji`：「定期扫描表情包目录并尝试将候选表情注册
        # 为可发送的表情。关闭后，聊天表情仍会为识别而缓存。」
        self.auto_register = auto_register
        self.content_filtration = content_filtration
        # 嵌入能力：`embed` 是 `async (text) -> np.ndarray | None`，与长期记忆
        # 共用同一个 provider，供 Planner 显式指定表情的语义匹配使用。
        self.embed = embed
        # 模型名用于判断已有向量是否还属于当前模型：换模型后维度乃至语义都
        # 不可比，必须整批重算，否则余弦相似度算出来是没有意义的数。
        self.embed_model = embed_model
        # 替换决策提示词里的机器人名字，与上游 `emoji_replace.prompt` 的占位符对齐
        self.nickname = nickname
        # 决策模型是否可用。`complete` 只是个回调，调不通时才表现为空串，无法在
        # 调用前判断；没有这道前置检查，provider 失效后每张候选表情都要走一次
        # 失败请求并各打三条日志，一轮维护就把日志刷满。
        self.complete_ready = complete_ready
        self._index_lock = asyncio.Lock()
        self._tag_lock = asyncio.Lock()
        self._pending_indexes: Dict[str, asyncio.Task] = {}
        self._index_requests: Set[str] = set()
        # 向量回填的轮转游标，避免排在前面的失败项永远挡住后面的
        self._backfill_cursor = 0
        # 按成功发送顺序记录；重复发送也占一次，最近一次使用重新开始冷却。
        self.recent_emoji_hashes: Deque[str] = deque(maxlen=RECENT_EMOJI_WINDOW)
        self._maintenance_wakeup_event: asyncio.Event = asyncio.Event()
        self._pending_description_tasks: Dict[str, asyncio.Task] = {}
        self._emoji_save_locks: WeakValueDictionary[str, asyncio.Lock] = WeakValueDictionary()

    def reload_runtime_config(
        self, *, embed_model: str, describer: Optional[Callable[[str, str], Awaitable[str]]],
    ) -> None:
        """响应配置热重载，重置维护循环等待时间以应用最新配置。"""
        self.max_reg = max(1, global_config.emoji.max_reg_num)
        self.do_replace = global_config.emoji.do_replace
        self.auto_register = global_config.emoji.steal_emoji
        self.content_filtration = global_config.emoji.content_filtration
        self.nickname = global_config.bot.nickname
        self.embed_model = embed_model
        self.describer = describer
        self._maintenance_wakeup_event.set()
        logger.info("[配置热重载] Emoji 模块配置已更新，将按新的检查间隔等待后执行维护")

    async def shutdown(self) -> None:
        """清理 EmojiManager 生命周期资源。"""
        tasks = list(self._pending_description_tasks.values()) + list(self._pending_indexes.values())
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._pending_indexes.clear()
        self._index_requests.clear()

    # ========== 路径 ==========

    def path_of(self, stored: str) -> Path:
        """把库里存的 `path` 还原成本机文件路径。

        老记录存的是绝对路径，插件目录改名（`astrbot_plugin_planner` ->
        `maibot`）后整批失效；因此新记录只存文件名，读取时拼当前目录。
        绝对路径仍然兼容：文件还在就用它，不在就按文件名回落到当前目录，
        这样迁移过目录的老库不必手工改库。
        """
        path = Path(stored)
        if not path.is_absolute():
            return self.emoji_dir / path.name
        if path.is_file():
            return path
        # 绝对路径已失效，按文件名找当前目录下的同名文件
        candidate = self.emoji_dir / path.name
        return candidate if candidate.is_file() else path

    # ========== 收集 ==========

    async def ensure_emoji_saved(self, emoji_bytes: bytes, *, emoji_hash: Optional[str] = None) -> str:
        """先缓存表情包文件与数据库记录，确保后续可按 hash 回填。"""
        if not _is_collected_emoji_size_allowed(len(emoji_bytes)):
            max_size_mb = global_config.emoji.max_emoji_size_mb
            raise ValueError(f"表情包大小超过收集上限 {max_size_mb:g} MB，跳过缓存")

        hash_str = (emoji_hash or hashlib.sha256(emoji_bytes).hexdigest())[:32]
        save_lock = self._emoji_save_locks.setdefault(hash_str, asyncio.Lock())
        async with save_lock:
            return await self._ensure_emoji_saved_locked(emoji_bytes, hash_str)

    async def _ensure_emoji_saved_locked(self, emoji_bytes: bytes, hash_str: str) -> str:
        """按 hash 串行化缓存写入，避免同一临时文件被并发消费，对齐上游 `_ensure_emoji_saved_locked()`。"""
        record = self.store.get_emoji(hash_str)
        if record is None and not await self.store.hooks.invoke("emoji.receive.before_cache", file_hash=hash_str):
            return ""
        if not record or record["no_file_flag"] or not self.path_of(record["path"]).is_file():
            logger.info(f"表情包不存在于数据库中，准备缓存新表情包，哈希值: {hash_str}")
            tmp_file_path = self.emoji_dir / f"{hash_str}.tmp"
            try:
                await run_sync_work(tmp_file_path.write_bytes, emoji_bytes)
                emoji = MaiEmoji(full_path=tmp_file_path, image_bytes=emoji_bytes)
                if not await emoji.calculate_hash_format():
                    raise ValueError(f"表情包格式识别失败，无法缓存: {tmp_file_path}")
                self.store.upsert_emoji(hash_str, emoji.file_name)
            finally:
                # 格式识别失败的临时文件不能进入数据库，也不能留给维护任务反复注册。
                tmp_file_path.unlink(missing_ok=True)
        if record and (
            _is_known_emoji_maintenance_record(record)
            or record["emotion_tags"] or record["content_tags"]
        ):
            return hash_str
        self._schedule_description_build(hash_str)
        return hash_str

    def _schedule_description_build(self, emoji_hash: str) -> None:
        """调度表情包描述后台构建任务，对齐上游 `_schedule_description_build()`。"""
        if self.describer is None or emoji_hash in self._pending_description_tasks:
            return
        task = asyncio.create_task(self._build_description_in_background(emoji_hash))
        self._pending_description_tasks[emoji_hash] = task
        task.add_done_callback(lambda finished_task: self._finalize_description_build(emoji_hash, finished_task))

    def _finalize_description_build(self, emoji_hash: str, task: asyncio.Task) -> None:
        """回收表情包描述后台构建任务，对齐上游 `_finalize_description_build()`。"""
        self._pending_description_tasks.pop(emoji_hash, None)
        if task.cancelled():
            return
        try:
            task.result()
        except Exception as exc:
            logger.debug(f"表情包描述后台任务结束时捕获异常，哈希值: {emoji_hash}，错误: {exc}")

    async def _build_description_in_background(self, emoji_hash: str) -> None:
        """在后台构建并缓存表情包描述。聊天收集只写标签，注册交给维护任务。"""
        try:
            logger.debug(f"表情包描述后台构建已开始，哈希值: {emoji_hash}")
            emoji = self.store.get_emoji(emoji_hash)
            if emoji and await self.build_emoji_description(emoji):
                schedule_emoji_index(self, emoji_hash)
            logger.debug(f"表情包描述后台构建完成，哈希值: {emoji_hash}")
        except Exception as exc:
            logger.warning(f"表情包描述后台构建失败，哈希值: {emoji_hash}，错误: {exc}")

    async def get_emoji_description(
        self,
        *,
        emoji_bytes: Optional[bytes] = None,
        emoji_hash: Optional[str] = None,
        wait_for_build: bool = True,
    ) -> Optional[Tuple[str, List[str]]]:
        """根据表情包哈希或字节获取描述与情绪标签，对齐上游 `get_emoji_description()`。"""
        if emoji_hash is None:
            if emoji_bytes is None:
                raise ValueError("获取表情包描述失败: 既没有提供表情包字节数据，也没有提供表情包哈希值")
            emoji_hash = hashlib.sha256(emoji_bytes).hexdigest()
        normalized_hash = emoji_hash.strip()[:32]
        record = self.get_emoji_by_hash_from_db(normalized_hash)
        if record and (record["emotion_tags"] or record["content_tags"]):
            if emoji_bytes and (record["no_file_flag"] or not self.path_of(record["path"]).is_file()):
                try:
                    await self.ensure_emoji_saved(emoji_bytes, emoji_hash=normalized_hash)
                except Exception as exc:
                    logger.warning(f"表情包缓存命中但本地文件缺失，回填失败: {exc}")
            tags = [*record["emotion_tags"], *record["content_tags"]]
            return "、".join(tags), list(record["emotion_tags"])
        if emoji_bytes is None:
            return None
        saved_hash = await self.ensure_emoji_saved(emoji_bytes, emoji_hash=normalized_hash)
        if not saved_hash:
            return None
        if not wait_for_build:
            return None
        pending = self._pending_description_tasks.get(saved_hash)
        if pending is not None:
            await pending
        else:
            current = self.store.get_emoji(saved_hash)
            if current and await self.build_emoji_description(current):
                schedule_emoji_index(self, saved_hash)
        refreshed = self.store.get_emoji(saved_hash)
        if not refreshed or not (refreshed["emotion_tags"] or refreshed["content_tags"]):
            return None
        tags = [*refreshed["emotion_tags"], *refreshed["content_tags"]]
        return "、".join(tags), list(refreshed["emotion_tags"])

    async def await_description(self, emoji_hash: str) -> Optional[Tuple[str, List[str]]]:
        """等一张表情包的后台描述构建结束，返回缓存里的描述与情绪标签。

        `get_emoji_description(wait_for_build=False)` 只登记并转后台构建，调用方
        拿不到描述。需要描述才能继续的地方（入站表情段）先走那次调用登记，再用
        本方法等待与读取，同一张表情不会因此重复请求视觉模型。
        """
        normalized_hash = str(emoji_hash or "").strip()[:32]
        if not normalized_hash:
            return None
        pending = self._pending_description_tasks.get(normalized_hash)
        if pending is not None:
            await asyncio.gather(pending, return_exceptions=True)
        record = self.get_emoji_by_hash_from_db(normalized_hash)
        if not record or not (record["emotion_tags"] or record["content_tags"]):
            return None
        tags = [*record["emotion_tags"], *record["content_tags"]]
        return "、".join(tags), list(record["emotion_tags"])

    def get_emoji_by_hash(self, emoji_hash: str) -> Optional[dict]:
        """按哈希获取已注册且文件存在的表情包记录，对齐上游 `get_emoji_by_hash()`。"""
        record = self.get_emoji_by_hash_from_db(emoji_hash)
        if not record or not record["registered"] or record["no_file_flag"]:
            return None
        return record if self.path_of(record["path"]).is_file() else None

    def get_emoji_by_hash_from_db(self, emoji_hash: str) -> Optional[dict]:
        """按哈希直接从数据库查询表情包记录，对齐上游 `get_emoji_by_hash_from_db()`。"""
        normalized_hash = str(emoji_hash or "").strip()[:32]
        if not normalized_hash:
            return None
        return self.store.get_emoji(normalized_hash)

    def _mark_emoji_vlm_processed(self, emoji_hash: str) -> bool:
        """标记表情包已完成视觉处理，对齐上游 `_mark_emoji_vlm_processed()`。"""
        return self.store.set_emoji_maintenance(emoji_hash[:32], processed=True)

    def ban_emoji(self, emoji_hash: str) -> bool:
        """禁用表情包并同时取消注册，对齐上游 `ban_emoji()`。"""
        return self.store.set_emoji_maintenance(emoji_hash[:32], banned=True)

    def unregister_emoji(self, emoji_hash: str) -> bool:
        """取消注册表情包，保留原文件与描述缓存，对齐上游 `unregister_emoji()`。"""
        return self.store.set_emoji_registered(emoji_hash[:32], False)

    def update_emoji_usage(self, emoji: dict) -> bool:
        """更新表情包使用情况，对齐上游 `update_emoji_usage()`。"""
        file_hash = str((emoji or {}).get("file_hash") or "").strip()
        if not file_hash:
            return False
        self.update_emoji_usage_by_hash(file_hash)
        return True

    def register_emoji_to_db(self, emoji_hash: str) -> EmojiRegisterStatus:
        """将已缓存的表情包注册到可发送池，对齐上游 `register_emoji_to_db()`。"""
        normalized_hash = str(emoji_hash or "").strip()[:32]
        record = self.store.get_emoji(normalized_hash)
        if not record or record["no_file_flag"] or not self.path_of(record["path"]).is_file():
            return "failed"
        if record["is_banned"] or record["registered"]:
            return "skipped"
        if not self.store.set_emoji_registered(normalized_hash, True):
            return "failed"
        schedule_emoji_index(self, normalized_hash)
        return "registered"

    # ========== 使用计数 ==========

    def update_emoji_usage_by_hash(self, file_hash: str) -> None:
        """记录一次真实发送，对应上游 `update_emoji_usage_by_hash()`。

        使用次数由 Planner 显式指定表情并真正发出后累加，最近发送记录供
        `semantic_match._select_match()` 的冷却权重使用。
        """
        self.store.bump_emoji_use(file_hash)
        self.recent_emoji_hashes.append(file_hash)

    async def replace_an_emoji_by_llm(self, new_emoji: dict, emojis: List[dict]) -> bool:
        """
        使用 LLM 决策替换一个表情包

        **不校验是否开启表情包偷取**

        Args:
            new_emoji: 新添加的表情包记录
            emojis: 可供替换的已注册表情包
        Returns:
            return (bool): 是否成功替换了一个表情包
        """
        if self.complete is None:
            logger.warning("[MaiBot] 未配置表情包替换决策模型，无法腾出注册位")
            return False
        probabilities = [1 / (emoji["use_count"] + 1) for emoji in emojis]
        selected_emojis = random.choices(
            emojis, weights=probabilities, k=min(MAX_EMOJI_FOR_PROMPT, len(emojis))
        )
        emoji_info_list: List[str] = []
        for i, emoji in enumerate(selected_emojis):
            time_str = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(emoji["created_at"]))
            description = "、".join([*emoji["emotion_tags"], *emoji["content_tags"]])
            emoji_info = (
                f"编号: {i + 1}\n描述: {description}\n使用次数: {emoji['use_count']}\n添加时间: {time_str}\n"
            )
            emoji_info_list.append(emoji_info)

        emoji_replace_prompt = load_prompt(
            "emoji_replace",
            nickname=self.nickname,
            emoji_num=str(len(emojis)),
            emoji_num_max=str(self.max_reg),
            emoji_list="\n".join(emoji_info_list),
            description="、".join([*new_emoji["emotion_tags"], *new_emoji["content_tags"]]) or "无描述",
        )
        try:
            decision = await self.complete(emoji_replace_prompt)
        except Exception as e:
            logger.warning(f"[MaiBot] 表情包替换决策失败，放弃本次替换: {e}")
            return False
        logger.info(f"[决策] 结果: {decision}")

        # 解析决策结果；兼容旧 prompt 的“删除编号X”，实际动作只取消注册。
        skip_decisions = ("不取消注册", "不删除", "do not unregister", "do not delete", "解除しない", "削除しない")
        if any(skip_text in decision.casefold() for skip_text in skip_decisions):
            logger.info("[决策] 不取消注册任何表情包")
            return False
        try:
            match = re.search(
                r"(?:取消注册|删除)编号(\d+)|(?:unregister|delete)\s+number\s+(\d+)|番号(\d+)を(?:解除|削除)",
                decision,
                re.IGNORECASE,
            )
        except Exception as e:
            logger.error(f"[决策] 解析决策结果时出错: {e}")
            return False
        if match:
            matched_number = next(group for group in match.groups() if group)
            emoji_index = int(matched_number) - 1  # 转换为0-based索引
            # 检查索引是否有效
            if 0 <= emoji_index < len(selected_emojis):
                emoji_to_unregister = selected_emojis[emoji_index]
                logger.info(f"[决策] 取消注册表情包: {emoji_to_unregister['file_hash']}")
                if self.store.set_emoji_registered(
                    new_emoji["file_hash"], True, replace_hash=emoji_to_unregister["file_hash"],
                ):
                    schedule_emoji_index(self, new_emoji["file_hash"])
                    logger.info(f"[register_emoji] 成功替换并注册新表情包: {new_emoji['file_hash']}")
                    return True
            else:
                logger.error(f"[决策] 无效的表情包编号: {emoji_index + 1}")
        else:
            logger.error("[决策] 未能解析取消注册编号")
        return False

    async def review_emoji_for_registration(self, path: Path) -> bool:
        """注册前审核表情包内容，审核关闭时直接通过。"""
        if not self.content_filtration:
            return True
        if self.describer is None:
            logger.warning(f"[表情包审查] 已启用内容过滤但未配置 VLM 模型，拒绝注册: {path.name}")
            return False
        try:
            llm_response = await self.describer(str(path), load_prompt("emoji_content_filtration"))
            if llm_response.strip() in ("是", "否"):
                return llm_response.strip() == "是"
            result = parse_llm_json(llm_response)
            if isinstance(result, dict) and result.get("allowed") is True:
                return True
        except Exception as e:
            logger.error(f"[表情包审查] 调用视觉模型审查表情包时出错: {e}")
            return False
        logger.warning(f"[表情包审查] 表情包内容不符合要求，拒绝注册: {path.name}")
        return False

    async def build_emoji_description(self, target_emoji: dict) -> bool:
        """构建并缓存表情包的情绪和画面标签。"""
        if self.describer is None:
            logger.info(f"[构建描述] 未配置 VLM 模型，跳过表情包识别和打标签: {target_emoji['path']}")
            return False

        try:
            description = await self.analyze_emoji_image(target_emoji, "emoji_grouped_tags")
            is_emoji, emotion, content = _parse_tags(description)
        except Exception as e:
            logger.error(f"[构建描述] 调用视觉模型生成表情包描述时出错: {e}", exc_info=True)
            return False
        digest = target_emoji["file_hash"]
        if is_emoji and not await self.store.hooks.invoke(
            "emoji.register.after_build_description", file_hash=digest, emotion=emotion, content=content,
        ):
            return False
        current = self.store.get_emoji(digest)
        if not current or current["registered"] or current["vlm_processed"]:
            return False
        if current["emotion_tags"] or current["content_tags"]:
            return False
        if not is_emoji:
            # 只删除聊天入口生成的缓存，不删除用户放入目录的原图。
            if Path(current["path"]).stem == digest:
                self.delete_emoji(current, keep_desc=False)
            else:
                self.store.set_emoji_maintenance(digest, processed=True)
            return False
        return self.store.update_emoji_tags(digest, emotion_tags=emotion, content_tags=content)

    async def analyze_emoji_image(self, emoji: dict, prompt_name: str) -> str:
        """为描述与分组标签共用静态图和 GIF 抽帧流程。"""
        path = self.path_of(emoji["path"])
        if not path.is_file():
            raise FileNotFoundError(path)
        return await self.describer(str(path), load_prompt(prompt_name))

    def delete_emoji(self, emoji: dict, keep_desc: bool = True) -> bool:
        """
        删除表情包的文件和数据库记录

        Args:
            emoji: 需要删除的表情包记录
            keep_desc (bool): 如果为 True，则删除文件后保留数据库描述缓存，并将 `no_file_flag`
                标记为 True；如果为 False，则同时删除数据库记录。默认为 True。
        Returns:
            return (bool): 删除是否成功
        """
        file_to_delete = self.path_of(emoji["path"])
        if file_to_delete.parent.resolve() == self.emoji_dir.resolve():
            try:
                file_to_delete.unlink()
                logger.info(f"[删除表情包] 成功删除表情包文件: {file_to_delete.name}")
            except FileNotFoundError:
                logger.warning(f"[删除表情包] 表情包文件 {file_to_delete.name} 不存在，跳过文件删除")
            except OSError as e:
                logger.error(f"[删除表情包] 删除表情包文件时出错: {e}")
                return False

        if keep_desc:
            self.store.set_emoji_no_file(emoji["file_hash"], True)
        else:
            self.store.delete_emoji(emoji["file_hash"])
        return True

    def check_emoji_file_integrity(self) -> int:
        """只维护记录与可发送池，不删除表情包目录中的图片文件。"""
        record_removal_count = 0
        with self.store._lock:
            for record in self.store.list_emojis():
                if record["no_file_flag"] or not self.path_of(record["path"]).is_file():
                    if record["registered"]:
                        logger.warning(
                            f"[完整性检查] 已注册表情包缺少实际文件，删除破损注册记录: id={record['id']}, path={record['path']}"
                        )
                        self.store.delete_emoji(record["file_hash"])
                        record_removal_count += 1
                    else:
                        logger.debug(
                            f"[完整性检查] 未注册表情包缺少实际文件，保留为描述缓存: id={record['id']}, path={record['path']}"
                        )
        return record_removal_count

    async def periodic_emoji_maintenance(self) -> None:
        """Run emoji maintenance tasks periodically."""
        from .semantic_match import backfill_emoji_index

        try:
            await run_sync_work(self.check_emoji_file_integrity)
            await backfill_emoji_index(self)
        except Exception:
            logger.exception("启动时检查表情包文件或补算向量索引失败")
        while True:
            wait_seconds = max(global_config.emoji.check_interval * 60, 60)
            try:
                await asyncio.wait_for(self._maintenance_wakeup_event.wait(), timeout=wait_seconds)
                self._maintenance_wakeup_event.clear()
                continue
            except asyncio.TimeoutError:
                self._maintenance_wakeup_event.clear()

            if self.auto_register and (self.do_replace or len(self.store.list_emojis(registered_only=True)) < self.max_reg):
                try:
                    await self.register_pending()
                except Exception as e:
                    logger.error(f"[emoji_maintenance] Failed to process emoji directory: {e}", exc_info=True)

            try:
                await run_sync_work(self.check_emoji_file_integrity)
            except Exception as e:
                logger.error(f"[emoji_maintenance] Maintenance task failed: {e}")
            try:
                await backfill_emoji_index(self)
            except Exception:
                logger.exception("定时补算表情包向量索引失败")

    async def register_pending(self) -> int:
        """扫描表情包目录，每轮只处理一张候选，避免积压文件连续触发模型请求。"""
        if not self.auto_register or self.describer is None:
            return 0
        self.emoji_dir.mkdir(parents=True, exist_ok=True)
        records = {self.path_of(item["path"]).resolve(): item for item in self.store.list_emojis()}
        logger.info("[emoji_maintenance] Scanning data/emoji for new emojis...")
        for emoji_file in self.emoji_dir.iterdir():
            # .tmp 由缓存流程管理，可能尚未完成写入或格式识别。
            if emoji_file.suffix.lower() not in _CACHE_EMOJI_EXTENSIONS:
                continue
            if not emoji_file.is_file() or emoji_file.is_symlink():
                continue
            resolved_file = emoji_file.absolute().resolve()
            record = records.get(resolved_file)
            if record and (
                _is_known_emoji_maintenance_record(record)
                or record["file_hash"] in self._pending_description_tasks
            ):
                continue
            file_size = emoji_file.stat().st_size
            if not _is_collected_emoji_size_allowed(file_size):
                logger.info(
                    f"[emoji_maintenance] Emoji file exceeds size limit "
                    f"{global_config.emoji.max_emoji_size_mb:g} MB, skipping: {emoji_file.name}"
                )
                continue
            if not await self.store.hooks.invoke(
                "emoji.maintenance.before_register", emoji=record or {"path": emoji_file.name},
            ):
                continue
            try:
                register_status = await self.register_emoji_by_filename(emoji_file, record)
            except Exception as e:
                logger.error(f"[emoji_maintenance] Failed to process {emoji_file.name}: {e}", exc_info=True)
                register_status = "failed"
            if register_status == "registered":
                return 1
            if register_status == "skipped":
                logger.debug(f"[emoji_maintenance] Emoji already registered, keep file: {emoji_file.name}")
                continue
            logger.debug(f"[emoji_maintenance] Emoji not registered, keep file: {emoji_file.name}")
            # 拒绝替换或处理失败也结束本轮，避免积压文件连续触发模型请求。
            break
        return 0

    async def register_emoji_by_filename(self, filename: Path, existing_record: Optional[dict] = None) -> EmojiRegisterStatus:
        """按文件名注册一张表情，优先复用聊天入口已生成的标签。"""
        file_full_path = filename.absolute().resolve()
        if not file_full_path.exists():
            logger.error(f"[register_emoji] Emoji file does not exist: {file_full_path}")
            return "failed"
        if existing_record is None:
            target_emoji = MaiEmoji(full_path=file_full_path)
            calc_success = await target_emoji.calculate_hash_format()
            if not calc_success:
                logger.error(f"[register_emoji] Failed to calculate hash and format: {file_full_path}")
                return "skipped"
            file_full_path = target_emoji.full_path
            digest = target_emoji.file_hash[:32]
            existing_record = self.store.get_emoji(digest)
            if existing_record and self.path_of(existing_record["path"]).is_file():
                return "skipped"
            self.store.upsert_emoji(digest, target_emoji.file_name)
        else:
            digest = existing_record["file_hash"]
            if existing_record["no_file_flag"]:
                self.store.set_emoji_no_file(digest, False)

        item = self.store.get_emoji(digest)
        if item is None or _is_known_emoji_maintenance_record(item):
            return "skipped"
        if not (item["emotion_tags"] or item["content_tags"]):
            if not await self.build_emoji_description(item):
                self._mark_emoji_vlm_processed(digest)
                logger.error(f"[register_emoji] Failed to build emoji description: {file_full_path}")
                return "failed"
            item = self.store.get_emoji(digest)

        if not await self.review_emoji_for_registration(file_full_path):
            self._mark_emoji_vlm_processed(digest)
            logger.error(f"[register_emoji] Emoji did not pass content review: {file_full_path}")
            return "failed"

        emojis = self.store.list_emojis(registered_only=True)
        if len(emojis) >= self.max_reg:
            if self.do_replace and self.complete_ready is not None and not self.complete_ready():
                return "failed"
            # 已有描述的候选也需要记录处理状态，避免拒绝替换后被维护任务反复选中。
            self._mark_emoji_vlm_processed(digest)
            if not self.do_replace:
                return "failed"
            logger.warning(f"[register_emoji] Emoji limit {self.max_reg} reached, trying replacement")
            replaced = await self.replace_an_emoji_by_llm(item, emojis)
            if not replaced:
                logger.error("[register_emoji] Failed to replace existing emoji")
                return "failed"
            return "registered"

        status = self.register_emoji_to_db(digest)
        if status != "registered":
            if status == "failed":
                logger.error(f"[register_emoji] Failed to register emoji in database: {file_full_path}")
            return status
        logger.info(f"[register_emoji] Registered new emoji: {file_full_path.name}")
        return "registered"
