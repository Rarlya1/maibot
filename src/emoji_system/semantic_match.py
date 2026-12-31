"""按表达意图匹配已注册表情。"""

from datetime import datetime
from math import exp, isfinite
from pydantic import BaseModel, Field, field_validator
from typing import TYPE_CHECKING, Dict, List, Tuple
import asyncio
import numpy as np
import random

from ..common.async_work import run_sync_work
from ..common.llm_json import validate_llm_json
from ..common.logger import get_logger

if TYPE_CHECKING:
    from .emoji_manager import EmojiManager

logger = get_logger("emoji_semantic_index")
RECENT_EMOJI_WINDOW = 2
_BACKFILL_BATCH_SIZE = 4
_COOLDOWN_SECONDS = 600.0
_RECENT_USE_WEIGHT = 0.2
_MATCH_SCORE_WINDOW = 0.1
_MATCH_TEMPERATURE = 0.05
_MATCH_CANDIDATE_LIMIT = 10


def _select_match(
    scores: Dict[str, float], emojis: Dict[str, dict], now: datetime, recent_hashes: List[str],
) -> str:
    """在相近的高分候选中抽样，时间与最近发送次数的冷却取更严格的一项。"""
    ranked = sorted(scores, key=scores.__getitem__, reverse=True)[:_MATCH_CANDIDATE_LIMIT]
    best_score = scores[ranked[0]]
    candidates = [key for key in ranked if best_score - scores[key] <= _MATCH_SCORE_WINDOW]
    weights: List[float] = []
    # 从旧到新覆盖，同一表情以最后一次发送为准。
    sends_since_use = {key: len(recent_hashes) - index - 1 for index, key in enumerate(recent_hashes)}
    for key in candidates:
        timestamp = emojis[key]["last_use_at"]
        last_used = datetime.fromtimestamp(timestamp) if timestamp else None
        recovery = 1.0 if last_used is None else min(
            1.0, max(0.0, (now - last_used).total_seconds()) / _COOLDOWN_SECONDS,
        )
        count_recovery = min(1.0, sends_since_use.get(key, RECENT_EMOJI_WINDOW) / RECENT_EMOJI_WINDOW)
        cooldown_weight = _RECENT_USE_WEIGHT + (1.0 - _RECENT_USE_WEIGHT) * min(recovery, count_recovery)
        weights.append(exp((scores[key] - best_score) / _MATCH_TEMPERATURE) * cooldown_weight)
    return random.choices(candidates, weights=weights, k=1)[0]


class EmojiTags(BaseModel):
    emotion_tags: List[str] = Field(max_length=5)
    content_tags: List[str] = Field(min_length=1, max_length=5)

    @field_validator("emotion_tags", "content_tags", mode="before")
    @classmethod
    def normalize_tags(cls, value: object) -> object:
        if isinstance(value, list) and all(isinstance(tag, str) for tag in value):
            return list(dict.fromkeys(tag.strip() for tag in value if tag.strip()))
        return value

    def embedding_texts(self) -> Dict[str, str]:
        texts = {"content": "、".join(self.content_tags)} if self.content_tags else {}
        if self.emotion_tags:
            texts["emotion"] = "、".join(self.emotion_tags)
        return texts


def _score_matches(query: np.ndarray, candidates: List[Tuple[str, np.ndarray]]) -> Dict[str, float]:
    if not candidates:
        return {}
    matrix = np.asarray([vector for _, vector in candidates], dtype=np.float64)
    query_vector = np.asarray(query, dtype=np.float64)
    query_norm = np.linalg.norm(query_vector)
    norms = np.linalg.norm(matrix, axis=1)
    valid = np.isfinite(matrix).all(axis=1) & np.isfinite(norms) & (norms > 0)
    if not isfinite(query_norm) or query_norm == 0 or not valid.any():
        raise ValueError("表情包语义匹配没有有效向量。")
    scores = (matrix[valid] / norms[valid, None]) @ (query_vector / query_norm)
    return {candidates[index][0]: float(score) for index, score in zip(np.flatnonzero(valid), scores, strict=True)}


async def _index_emoji(manager: "EmojiManager", emoji_hash: str) -> int:
    """每次只补算尚未建立索引的标签维度，返回实际写入的向量数。"""
    config_key = manager.embed_model
    if manager.describer is not None:
        async with manager._tag_lock:
            emoji = await run_sync_work(manager.store.get_emoji, emoji_hash)
            if emoji is None or emoji["is_banned"]:
                return 0
            if emoji["registered"] and not (emoji["emotion_tags"] or emoji["content_tags"]):
                raw = await manager.analyze_emoji_image(emoji, "emoji_grouped_tags")
                tags = validate_llm_json(raw, EmojiTags)
                current = manager.store.get_emoji(emoji_hash)
                if not current or not current["registered"] or current["emotion_tags"] or current["content_tags"]:
                    return 0
                manager.store.update_emoji_tags(
                    emoji_hash, emotion_tags=tags.emotion_tags, content_tags=tags.content_tags,
                )
    if not config_key or manager.embed is None:
        return 0
    indexed = 0
    # 注册和定时补算可能同时命中同一个描述。串行去重也避免集中占用 Embedding 服务。
    async with manager._index_lock:
        emoji = await run_sync_work(manager.store.get_emoji, emoji_hash)
        if emoji is None or emoji["is_banned"] or manager.embed_model != config_key:
            return 0
        # 存储层返回已分组的标签，人工编辑允许只保留情绪维。
        tags = EmojiTags.model_construct(**emoji)
        for axis, label in tags.embedding_texts().items():
            models = await run_sync_work(manager.store.emoji_vector_models, axis)
            if models.get(emoji_hash) == config_key:
                continue
            try:
                vector = await manager.embed(label)
                if vector is None or not np.isfinite(vector).all() or not vector.any():
                    raise ValueError("表情描述的嵌入向量无效。")
                with manager.store._lock:
                    current = manager.store.get_emoji(emoji_hash)
                    if current is None or current["is_banned"] or manager.embed_model != config_key:
                        break
                    if current[f"{axis}_tags"] != emoji[f"{axis}_tags"]:
                        continue
                    manager.store.set_emoji_vector(emoji_hash, axis, config_key, vector)
                    indexed += 1
            except Exception:
                logger.warning("表情包描述索引计算失败，下次维护时重试", exc_info=True)
    return indexed


def schedule_emoji_index(manager: "EmojiManager", emoji_hash: str) -> None:
    """注册提交后立即在主循环排队，注册流程无需等待模型请求。"""
    if not (manager.describer or manager.embed_model):
        return
    # 同一表情只运行一个任务。在途编辑合并成一次新请求，按最新标签补算。
    requests = manager._index_requests
    requests.add(emoji_hash)
    if emoji_hash in manager._pending_indexes:
        return

    async def index_registered() -> None:
        try:
            while emoji_hash in requests:
                requests.remove(emoji_hash)
                try:
                    await _index_emoji(manager, emoji_hash)
                except Exception:
                    logger.warning(f"表情包索引计算失败，下次维护时重试: hash={emoji_hash}", exc_info=True)
        finally:
            manager._pending_indexes.pop(emoji_hash, None)

    manager._pending_indexes[emoji_hash] = asyncio.create_task(index_registered())


async def backfill_emoji_index(manager: "EmojiManager", limit: int = _BACKFILL_BATCH_SIZE) -> int:
    """每轮只补一小批，失败条目下一轮轮转重试。"""
    config_key = manager.embed_model
    can_tag = manager.describer is not None
    if limit <= 0 or not (can_tag or config_key):
        return 0
    indexed = {
        axis: await run_sync_work(manager.store.emoji_vector_models, axis)
        for axis in ("emotion", "content")
    } if config_key else {}
    emojis = await run_sync_work(manager.store.list_emojis, registered_only=True)
    emojis.sort(key=lambda emoji: emoji["file_hash"])
    if not emojis:
        return 0
    cursor = manager._backfill_cursor % len(emojis)
    attempted = 0
    written = 0
    for offset, emoji in enumerate(emojis[cursor:] + emojis[:cursor]):
        emoji_hash = emoji["file_hash"]
        tags = EmojiTags.model_construct(**emoji) if emoji["emotion_tags"] or emoji["content_tags"] else None
        needs_vectors = tags is not None and config_key and any(
            indexed[axis].get(emoji_hash) != config_key for axis in tags.embedding_texts()
        )
        if not ((can_tag and tags is None) or needs_vectors):
            continue
        try:
            written += await _index_emoji(manager, emoji_hash)
        except Exception:
            logger.warning(f"表情包回填失败: hash={emoji_hash}", exc_info=True)
        manager._backfill_cursor = cursor + offset + 1
        attempted += 1
        if attempted >= limit:
            break
    return written


async def match_emoji_description(manager: "EmojiManager", emotion: str, *, content: str = "") -> dict:
    """只查询指定的维度。多个维度同时指定时对余弦相似度取平均。"""
    queries = {axis: text.strip() for axis, text in (("emotion", emotion), ("content", content)) if text.strip()}
    if not queries:
        raise ValueError("请提供表情的情绪或画面内容。")
    config_key = manager.embed_model
    if not config_key or manager.embed is None:
        raise ValueError("未配置表情语义匹配所需的 Embedding 模型。")
    emojis = {item["file_hash"]: item for item in await run_sync_work(manager.store.list_emojis, registered_only=True)}
    candidates = list(emojis)
    for axis in queries:
        indexed = await run_sync_work(manager.store.emoji_vector_models, axis)
        candidates = [key for key in candidates if indexed.get(key) == config_key]
    if not candidates:
        raise ValueError("当前没有完成所需维度向量索引的可用表情包。")
    query_vectors = await asyncio.gather(
        *(manager.embed(text) for text in queries.values()), return_exceptions=True,
    )
    if manager.embed_model != config_key:
        raise ValueError("表情语义匹配期间 Embedding 模型配置发生变化。")
    totals = dict.fromkeys(candidates, 0.0)
    for axis, query in zip(queries, query_vectors, strict=True):
        if isinstance(query, BaseException):
            raise query
        if query is None:
            raise ValueError("表情包语义匹配没有有效向量。")
        vectors = await run_sync_work(manager.store.emoji_vectors, axis, config_key)
        entries = [(key, vectors[key]) for key in totals if key in vectors and vectors[key].size == query.size]
        scores = await asyncio.to_thread(_score_matches, query, entries)
        totals = {key: totals[key] + score for key, score in scores.items()}
    # 请求和打分期间可能发生禁用、注销或编辑，发送前只保留仍可用的原候选。
    available = {item["file_hash"]: item for item in await run_sync_work(manager.store.list_emojis, registered_only=True)}
    if manager.embed_model != config_key:
        raise ValueError("表情语义匹配期间 Embedding 模型配置发生变化。")
    totals = {
        key: value for key, value in totals.items()
        if key in available and all(available[key][f"{axis}_tags"] == emojis[key][f"{axis}_tags"] for axis in queries)
    }
    if not totals:
        raise ValueError("当前 Embedding 模型空间中没有已索引的可用表情包。")
    scores = {key: total / len(queries) for key, total in totals.items()}
    return available[_select_match(scores, available, datetime.now(), list(manager.recent_emoji_hashes.copy()))]
