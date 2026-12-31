"""按会话登记黑话、累积证据和推断含义。

以上游 MaiBot v1.4.5 `src/learners/jargon_miner.py` 为蓝本，将 ORM/LLM/Hook 边界
适配到插件本地 `MemoryStore`、`provider` 回调和 `FeatureHooks`。
"""

from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Dict, List, Optional, Set, Tuple, TypedDict
import asyncio
import json

from ..common.llm_json import parse_llm_json
from ..common.logger import get_logger
from ..common.prompt_i18n import load_prompt
from ..config.config import global_config
from ..storage import MemoryStore

from .expression_utils import is_single_char_jargon

logger = get_logger("jargon")

JARGON_INFERENCE_THRESHOLDS = [4, 8, 25, 100]


class JargonEvidenceMessageRef(TypedDict):
    platform: str
    message_id: str


JargonEvidenceMessageGroup = List[JargonEvidenceMessageRef]


class JargonEntry(TypedDict):
    content: str
    evidence_messages: List[JargonEvidenceMessageGroup]


class JargonMeaningEntry(TypedDict):
    content: str
    meaning: str


@dataclass
class JargonReport:
    """一批黑话学习的计数，口径对齐上游 `_log_jargon_update_process()`。

    上游记 `parsed / accepted / skipped / saved / updated`：parsed 是模型原始
    条数，accepted 通过内容与来源校验，skipped 是其中被拦下的（含「人工固定
    过」这种不算失败的情形），saved 新增行，updated 是已有词条累加次数。
    """

    parsed: int = 0
    accepted: int = 0
    saved: int = 0
    updated: int = 0
    manual_skipped: int = 0


class JargonMiner:
    def __init__(self, store: MemoryStore) -> None:
        self.store = store

        # Cache 相关（按 (session_id, content) -> jargon_id 维护，LRU 上限 50）
        self.cache_limit = 50
        self.cache: OrderedDict[Tuple[str, str], int] = OrderedDict()
        self._inference_cache: OrderedDict[Tuple, dict] = OrderedDict()
        self._inference_slots = asyncio.Semaphore(3)
        # 黑话提取锁，防止并发执行
        self._extraction_lock = asyncio.Lock()

    @staticmethod
    def _coerce_int(value: Any, default: int) -> int:
        """将任意值安全转换为整数。"""

        try:
            return int(value)
        except (TypeError, ValueError):
            return default

    @staticmethod
    def _serialize_jargon_entries(entries: List[JargonEntry]) -> List[Dict[str, object]]:
        """将黑话条目列表序列化为 Hook 可传输结构。"""

        return [
            {
                "content": str(entry["content"]).strip(),
                "raw_content": sorted(
                    str(item).strip() for item in entry.get("raw_content", ()) if str(item).strip()
                ),
                "evidence_messages": entry["evidence_messages"],
            }
            for entry in entries
            if str(entry["content"]).strip()
        ]

    @classmethod
    def _deserialize_jargon_entries(cls, raw_entries: Any) -> List[JargonEntry]:
        """从 Hook 载荷恢复黑话条目列表。"""

        if not isinstance(raw_entries, list):
            return []

        normalized_entries: List[JargonEntry] = []
        for raw_entry in raw_entries:
            if not isinstance(raw_entry, dict):
                continue
            content = str(raw_entry.get("content") or "").strip()
            if not content:
                continue
            evidence_messages = cls._normalize_evidence_message_groups(raw_entry.get("evidence_messages"))
            normalized_entries.append({"content": content, "evidence_messages": evidence_messages})
        return normalized_entries

    @staticmethod
    def _normalize_evidence_message_groups(raw_groups: Any) -> List[JargonEvidenceMessageGroup]:
        """规范化黑话证据消息引用。"""

        if not isinstance(raw_groups, list):
            return []

        normalized_groups: List[JargonEvidenceMessageGroup] = []
        seen_groups: Set[Tuple[Tuple[str, str], ...]] = set()
        for raw_group in raw_groups:
            if not isinstance(raw_group, list):
                continue
            group: JargonEvidenceMessageGroup = []
            seen_refs: Set[Tuple[str, str]] = set()
            for raw_ref in raw_group:
                if not isinstance(raw_ref, dict):
                    continue
                platform = str(raw_ref.get("platform") or "").strip()
                message_id = str(raw_ref.get("message_id") or "").strip()
                if not platform or not message_id:
                    continue
                ref_key = (platform, message_id)
                if ref_key in seen_refs:
                    continue
                seen_refs.add(ref_key)
                group.append({"platform": platform, "message_id": message_id})
            if not group:
                continue
            group_key = tuple((ref["platform"], ref["message_id"]) for ref in group)
            if group_key in seen_groups:
                continue
            seen_groups.add(group_key)
            normalized_groups.append(group)
        return normalized_groups

    def get_cached_jargons(self, session_id: str) -> List[str]:
        """仅取仍归当前会话所有的缓存词条，删除或重命名后立即失效。"""

        cached_jargons: List[str] = []
        for key, jargon_id in list(self.cache.items()):
            owner, word = key
            if owner != session_id:
                continue
            row = self.store.get_jargon(jargon_id)
            if not row or row["content"] != word or session_id not in self.store.jargon_session_ids(row):
                del self.cache[key]
                continue
            cached_jargons.append(word)
        return cached_jargons

    @staticmethod
    def _format_evidence_context_segments(context_texts: List[str]) -> str:
        """把多个证据上下文组格式化为明确分隔的对话片段。"""

        return "\n\n".join(
            f"【对话片段 {index}】\n{context_text}" for index, context_text in enumerate(context_texts, start=1)
        )

    @staticmethod
    def _load_json_list(value: Optional[str], field_name: str) -> List[Any]:
        """读取 JSON 列表字段，格式错误时返回空列表并记录日志。"""

        if not value:
            return []
        try:
            parsed = json.loads(value)
        except (json.JSONDecodeError, TypeError):
            logger.warning(f"无法解析黑话 {field_name} 字段，按空列表处理")
            return []
        return parsed if isinstance(parsed, list) else []

    def _load_evidence_contexts_with_cleanup(
        self,
        session_id: str,
        jargon_obj: dict,
    ) -> Tuple[List[str], Optional[str], bool]:
        """从证据消息还原本次文字正文，剔除无文字消息和包含缺失消息的证据组。"""

        if session_id not in self.store.jargon_session_ids(jargon_obj):
            return [], jargon_obj.get("evidence_messages"), False

        sources = self.store.jargon_sources(jargon_obj["id"], session_id)
        evidence = self._load_json_list(jargon_obj.get("evidence_messages"), "evidence_messages")
        evidence_groups = self._normalize_evidence_message_groups(evidence)
        context_texts: List[str] = []

        # 旧库按空行分隔文本片段，早期仅保存了来源正文的记录没有引用组。
        legacy_lines = [item for item in evidence if isinstance(item, str)]
        lines = list(legacy_lines)
        if not evidence_groups:
            lines.extend(item["body"] for item in sources)
        context_lines: List[str] = []
        for line in lines:
            if line.strip():
                context_lines.append(f"[{len(context_lines) + 1}] {line.strip()}")
            elif context_lines:
                context_texts.append("\n".join(context_lines))
                context_lines = []
        if context_lines:
            context_texts.append("\n".join(context_lines))

        bodies = {item["message_id"]: item["body"] for item in sources}
        valid_groups: List[JargonEvidenceMessageGroup] = []
        removed_count = 0
        for group in evidence_groups:
            if any(ref["message_id"] not in bodies for ref in group):
                removed_count += 1
                continue
            group_lines: List[str] = []
            valid_group: JargonEvidenceMessageGroup = []
            for ref in group:
                message_text = bodies[ref["message_id"]].strip()
                if message_text:
                    group_lines.append(f"[{len(group_lines) + 1}] {message_text}")
                    valid_group.append(ref)

            context_text = "\n".join(group_lines)
            if context_text:
                context_texts.append(context_text)
                valid_groups.append(valid_group)
            else:
                removed_count += 1

        remaining_items: List[Any] = [*legacy_lines, *valid_groups]
        cleaned_evidence_messages = json.dumps(remaining_items, ensure_ascii=False) if remaining_items else None
        changed = removed_count > 0 or cleaned_evidence_messages != jargon_obj.get("evidence_messages")
        if removed_count:
            logger.info(f"jargon {jargon_obj['content']} 移除了 {removed_count} 组缺失或无有效文本的证据消息引用")
        return context_texts, cleaned_evidence_messages, changed

    def _load_evidence_contexts(self, session_id: str, jargon_obj: dict) -> List[str]:
        """按原会话和消息编号还原顶层正文，丢弃缺少任一引用的对话片段。"""

        context_texts, _, _ = self._load_evidence_contexts_with_cleanup(session_id, jargon_obj)
        return context_texts

    def _cleanup_jargon_evidence_messages(
        self,
        jargon_obj: dict,
        cleaned_evidence_messages: Optional[str],
    ) -> None:
        """写回清理后的证据消息引用。"""

        jargon_id = jargon_obj.get("id")
        if not jargon_id:
            return
        if jargon_obj.get("created_by") == "manual":
            return
        if hasattr(self.store, "set_jargon_evidence_messages"):
            self.store.set_jargon_evidence_messages(
                jargon_id,
                cleaned_evidence_messages,
                expected_timestamp=jargon_obj.get("updated_timestamp"),
            )
            jargon_obj["evidence_messages"] = cleaned_evidence_messages

    def _modify_jargon_entry(
        self,
        jargon_obj: dict,
        *,
        meaning: str,
        is_jargon: Optional[bool],
        last_inference_count: int,
        is_complete: Optional[bool] = None,
    ) -> None:
        """对齐上游 `_modify_jargon_entry()`：写回推断结果，跳过人工记录。"""

        if jargon_obj.get("created_by") == "manual":
            logger.debug(f"黑话 '{jargon_obj['content']}' 是手动记录，跳过推断结果写回")
            return
        jargon_id = jargon_obj.get("id")
        if not jargon_id:
            raise ValueError("jargon_obj must have id to update")
        updated = self.store.update_jargon(
            jargon_id,
            meaning,
            is_jargon=is_jargon,
            last_inference_count=last_inference_count,
            expected_timestamp=jargon_obj.get("updated_timestamp"),
        )
        return updated

    async def infer_meaning(
        self,
        session_id: str,
        jargon_obj: dict,
        provider: Callable[..., Awaitable[str]],
    ) -> None:
        """对黑话条目执行三段式含义推断。"""

        content = jargon_obj["content"]
        if jargon_obj.get("created_by") == "manual":
            logger.debug(f"jargon {content} 是手动记录，跳过含义推断")
            return

        async with self._inference_slots:
            raw_content_list, cleaned_evidence_messages, evidence_changed = await asyncio.to_thread(
                self._load_evidence_contexts_with_cleanup, session_id, jargon_obj
            )
            if not raw_content_list:
                if evidence_changed:
                    await asyncio.to_thread(
                        self._cleanup_jargon_evidence_messages, jargon_obj, cleaned_evidence_messages
                    )
                logger.warning(f"jargon {content} 没有可用证据上下文，跳过推断")
                return

            # 获取当前 count 和上一次的 meaning
            current_count = self._coerce_int(jargon_obj.get("count"), 0)
            previous_meaning = str(jargon_obj.get("meaning") or "").strip()
            key = (session_id, content, previous_meaning, tuple(raw_content_list))
            comparison_result: Dict[str, Any] = {}

            if key in self._inference_cache:
                result = self._inference_cache[key].copy()
                self._inference_cache.move_to_end(key)
            else:
                # 步骤1: 基于 raw_content 和 content 推断
                raw_content_text = self._format_evidence_context_segments(raw_content_list)

                # 只要已有上一次推断含义，就放入 prompt 作为参考。
                previous_meaning_section = ""
                previous_meaning_instruction = ""
                if previous_meaning:
                    previous_meaning_section = f"\n**上一次推断的含义（仅供参考）**\n{previous_meaning}"
                    previous_meaning_instruction = "- 请参考上一次推断的含义，结合新的上下文信息，给出更准确或更新的推断结果"

                prompt1 = load_prompt(
                    "jargon_inference_with_context",
                    bot_name=global_config.bot.nickname,
                    content=str(content),
                    raw_content_list=raw_content_text,
                    previous_meaning_section=previous_meaning_section,
                    previous_meaning_instruction=previous_meaning_instruction,
                )
                llm_response_1 = await provider(prompt1)
                if not llm_response_1:
                    logger.warning(f"jargon {content} 推断1失败：无响应")
                    return

                # 解析推断1结果
                inference1 = self._parse_result(llm_response_1)
                if not inference1:
                    logger.warning(f"jargon {content} 推断1解析失败")
                    return

                no_info = inference1.get("no_info", False)
                raw_meaning1 = inference1.get("meaning", "")
                if no_info is True or not raw_meaning1:
                    logger.info(f"jargon {content} 推断1表示信息不足无法推断，放弃本次推断，待下次更新")
                    # 更新最后一次判定的 count 值，避免在同一阈值重复尝试
                    result = {}
                elif not isinstance(raw_meaning1, str):
                    logger.warning(f"jargon {content} 推断1含义格式错误")
                    return
                else:
                    meaning1 = raw_meaning1.strip()
                    if not meaning1:
                        logger.info(f"jargon {content} 推断1表示信息不足无法推断，放弃本次推断，待下次更新")
                        result = {}
                    else:
                        # 步骤2: 基于 content-only 进行推断
                        prompt2 = load_prompt("jargon_inference_content_only", content=content)
                        llm_response_2 = await provider(prompt2)
                        if not llm_response_2:
                            logger.warning(f"jargon {content} 推断2失败：无响应")
                            return

                        # 解析推断2结果
                        inference2 = self._parse_result(llm_response_2)
                        if not inference2 or not inference2.get("meaning"):
                            logger.warning(f"jargon {content} 推断2解析失败")
                            return

                        # 步骤3: 比较两个推断结果
                        prompt3 = load_prompt(
                            "jargon_compare_inference",
                            inference1=json.dumps(inference1, ensure_ascii=False),
                            inference2=json.dumps(inference2, ensure_ascii=False),
                        )
                        llm_response_3 = await provider(prompt3)
                        if not llm_response_3:
                            logger.warning(f"jargon {content} 比较失败：无响应")
                            return

                        parsed_comparison = self._parse_result(llm_response_3)
                        if not parsed_comparison or not isinstance(parsed_comparison.get("is_similar"), bool):
                            logger.warning(f"jargon {content} 比较解析失败")
                            return

                        comparison_result = dict(parsed_comparison)
                        is_similar = comparison_result["is_similar"]
                        is_jargon = not is_similar  # 如果相似，说明不是黑话；如果有差异，说明是黑话
                        inferred_meaning = meaning1[:200]
                        finalized_meaning = inferred_meaning if is_jargon else previous_meaning
                        result = {"meaning": finalized_meaning, "is_jargon": is_jargon}
                        self._inference_cache[key] = result.copy()
                        if len(self._inference_cache) > self.cache_limit:
                            self._inference_cache.popitem(last=False)

            if not await self.store.hooks.invoke(
                "jargon.inference.before_finalize",
                session_id=session_id,
                result=result,
            ):
                return

            finalized_meaning = result.get("meaning", previous_meaning)
            finalized_is_jargon = result.get("is_jargon", jargon_obj.get("is_jargon"))
            is_complete = current_count >= 100

            try:
                updated_row = self._modify_jargon_entry(
                    jargon_obj,
                    meaning=finalized_meaning,
                    is_jargon=finalized_is_jargon,
                    last_inference_count=current_count,
                    is_complete=is_complete,
                )
            except Exception as e:
                logger.error(f"jargon {content} 推断结果更新失败: {e}")
                return

            if result and updated_row:
                logger.debug(
                    f"jargon {content} 推断完成: is_jargon={finalized_is_jargon}, "
                    f"meaning={updated_row.get('meaning')}, last_inference_count={current_count}, "
                    f"is_complete={is_complete}"
                )
                if finalized_is_jargon:
                    meaning_text = updated_row.get("meaning") or "无详细说明"
                    if updated_row.get("is_global"):
                        logger.info(f"[黑话]{content}的含义是 {meaning_text}")
                    else:
                        logger.info(f"[{session_id}]{content}的含义是 {meaning_text}")
                else:
                    logger.info(f"[{session_id}]{content} 不是黑话")

    async def _infer_meaning_by_id(
        self,
        session_id: str,
        jargon_id: int,
        provider: Callable[..., Awaitable[str]],
    ) -> None:
        """按 ID 读取最新黑话记录并执行推断，对齐上游 `_infer_meaning_by_id()`。"""

        jargon_obj = self.store.get_jargon(jargon_id)
        if jargon_obj:
            await self.infer_meaning(session_id, jargon_obj, provider)

    def _add_to_cache(self, session_id: str, content: str, jargon_id: int) -> None:
        """将黑话内容添加到缓存，并维护缓存大小（过滤单字黑话）。"""

        content = content.strip()
        if is_single_char_jargon(content):
            return
        key = (session_id, content)
        self.cache[key] = jargon_id
        self.cache.move_to_end(key)
        if len(self.cache) > self.cache_limit:
            removed_key, _ = self.cache.popitem(last=False)
            logger.debug(f"缓存已满，移除最旧的黑话: {removed_key[1]}")

    async def process_extracted_entries(
        self,
        session_id: str,
        entries: List[JargonEntry],
        source_texts: Dict[Tuple[str, str], str],
        provider: Callable[..., Awaitable[str]],
        report: JargonReport,
        person_name_filter: Optional[Callable[[str], bool]] = None,
    ) -> Tuple[int, int]:
        """合并同一批次的黑话证据，每个词条只计一次，按门槛推断含义。"""

        if not entries:
            return 0, 0

        merged_entries: Dict[str, JargonEntry] = {}
        for entry in entries:
            content = entry["content"].strip()
            if not content:
                continue
            if person_name_filter and person_name_filter(content):
                logger.info(f"条目 '{content}' 包含人物名称，已过滤")
                continue

            evidence_groups = entry["evidence_messages"]
            if content in merged_entries:
                merged_entries[content]["evidence_messages"] = self._merge_evidence_message_groups(
                    merged_entries[content]["evidence_messages"],
                    evidence_groups,
                )
            else:
                merged_entries[content] = {
                    "content": content,
                    "evidence_messages": self._merge_evidence_message_groups([], evidence_groups),
                }

        uniq_entries: List[JargonEntry] = list(merged_entries.values())
        pending_ids: List[int] = []
        saved = 0
        updated = 0

        for entry in uniq_entries:
            content = entry["content"]
            evidence_messages = entry["evidence_messages"]
            sources = {
                ref["message_id"]: source_texts[ref["platform"], ref["message_id"]][:300]
                for group in evidence_messages
                for ref in group
                if (ref["platform"], ref["message_id"]) in source_texts
            }
            report.accepted += 1
            row = self.store.upsert_jargon(
                session_id,
                content,
                sources=list(sources.items()),
                evidence_groups=evidence_messages,
            )
            # 人工固定的词条既不累加次数，也不推断；仍记入缓存对齐上游语义。
            if row["created_by"] == "manual":
                report.manual_skipped += 1
                self._add_to_cache(session_id, content, row["id"])
                continue

            self._add_to_cache(session_id, content, row["id"])
            if row["count"] == 1:
                report.saved += 1
                saved += 1
            else:
                report.updated += 1
                updated += 1
            if self._should_infer_meaning(row):
                pending_ids.append(row["id"])

        if uniq_entries:
            jargon_str = ",".join(entry["content"] for entry in uniq_entries)
            logger.info(f"[{session_id}]疑似黑话: {jargon_str}")

        if saved or updated:
            logger.debug(f"jargon写入: 新增 {saved} 条，更新 {updated} 条，session_id={session_id}")

        if pending_ids:
            await asyncio.gather(
                *(self._infer_meaning_by_id(session_id, jargon_id, provider) for jargon_id in pending_ids)
            )
        return saved, updated

    @classmethod
    def _merge_evidence_message_groups(
        cls,
        current_groups: List[JargonEvidenceMessageGroup],
        new_groups: List[JargonEvidenceMessageGroup],
    ) -> List[JargonEvidenceMessageGroup]:
        """合并证据消息引用组并保持顺序去重。"""

        merged_groups = cls._normalize_evidence_message_groups(current_groups)
        seen_groups = {tuple((ref["platform"], ref["message_id"]) for ref in group) for group in merged_groups}
        for group in cls._normalize_evidence_message_groups(new_groups):
            group_key = tuple((ref["platform"], ref["message_id"]) for ref in group)
            if group_key in seen_groups:
                continue
            seen_groups.add(group_key)
            merged_groups.append(group)
        return merged_groups

    def _parse_result(self, response: str) -> Optional[Dict[str, Any]]:
        try:
            result = parse_llm_json(response)
        except Exception:
            try:
                result = parse_llm_json(response, repair=True)
            except Exception as e2:
                logger.error(f"推断结果解析失败: {e2}")
                return None
        if not isinstance(result, dict):
            logger.warning("推断结果格式错误")
            return None
        return result

    def _should_infer_meaning(self, jargon_obj: dict) -> bool:
        """
        判断是否需要进行含义推断
        在 count 达到 4, 8, 25, 100 时进行推断
        并且 count 必须大于 last_inference_count，避免重启后重复判定
        如果 is_complete 为 True，不再进行推断
        """
        # 如果已完成所有推断，不再推断
        if jargon_obj.get("created_by") == "manual":
            return False

        if jargon_obj.get("is_complete"):
            return False

        count = self._coerce_int(jargon_obj.get("count"), 0)
        last_inference = self._coerce_int(jargon_obj.get("last_inference_count"), 0)

        if count < JARGON_INFERENCE_THRESHOLDS[0]:
            return False
        # 如果 count 没有超过上次判定值，不需要判定
        if count <= last_inference:
            return False

        next_threshold = next(
            (threshold for threshold in JARGON_INFERENCE_THRESHOLDS if threshold > last_inference),
            None,
        )
        # 如果没有找到下一个阈值，说明已经超过 100，不应该再推断
        return False if next_threshold is None else count >= next_threshold
