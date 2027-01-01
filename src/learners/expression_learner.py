"""表达学习：从群聊里总结「当 AAAA 时，可以 BBBB」。

以上游 MaiBot v1.4.5 `src/learners/expression_learner.py` 为蓝本，将数据库与
LLM 边界适配到插件本地 `MemoryStore` 与 `provider`。
"""

from collections import OrderedDict
from copy import copy
from dataclasses import dataclass
from typing import Awaitable, Callable, List, Optional, Set, Tuple

from ...astrbot_compat.adapters.learning import generate_response_with_context
from ..chat.message_receive.message import SessionMessage
from ..chat.replyer.expression_vector_index import ExpressionVectorIndex
from ..common.async_work import run_sync_work
from ..common.data_models.message_component_data_model import MessageSequence, TextComponent
from ..common.llm_json import parse_llm_json
from ..common.logger import get_logger
from ..common.prompt_i18n import load_prompt
from ..config.config import global_config
from ..llm_models.payload_content.context_item import ContextItem, ContextItemBuilder, RoleType
from ..storage import MemoryStore
from .expression_style_utils import normalize_expression_style_for_learning
from .expression_utils import (
    check_expression_suitability,
    parse_expression_response,
)
from .learning_text import extract_learning_text

logger = get_logger("expressor")

# 单批最多接受的候选条数，超出视为模型跑偏、整批丢弃；对齐上游 20 条上限
MAX_CANDIDATES = 20


@dataclass
class ExpressionReport:
    """一批表达学习的计数，口径对齐上游 `表达学习完成 候选=… 写入=…`。

    上游只用两个数：候选数与写入数，差值就是被拦下的量，但不区分拦在
    哪一环。这里把各环节拆开，排错时不必再靠日志逐条回翻。
    写入含重复出现的加权，`new` 是其中真正新增的行。
    """

    parsed: int = 0
    passed: int = 0
    rejected: int = 0
    written: int = 0
    new: int = 0
    # 超单批上限时整批丢弃：此时候选数与过滤数都为 0 并不代表模型没答
    over_limit: bool = False


class ExpressionLearner:
    """表达方式的抽取、过滤、逐条自检与入库。"""

    def __init__(self, store: MemoryStore, provider: Callable[..., Awaitable[str]]) -> None:
        self.store = store
        self.provider = provider
        self._indexes: OrderedDict[Tuple[str, str, int], ExpressionVectorIndex] = OrderedDict()
        self.learning_status = "pending"
        self.learning_detail = ""

    @staticmethod
    def _prepare_learning_messages(
        messages: List[SessionMessage],
        *,
        session_id: Optional[str] = None,
    ) -> List[SessionMessage]:
        """为学习创建仅含顶层文字的消息副本，不解析其他组件。"""

        learning_messages: List[SessionMessage] = []
        for message in messages:
            if session_id is not None and (message.session_id != session_id or message.is_notify):
                continue
            # 仅白名单文字组件，引用、转发、图片描述和语音转写都不作为学习正文。
            text = extract_learning_text(message.raw_message)
            # 不改写聊天上下文中的原始组件或完整文本；请求构建与来源过滤共用这些副本。
            learning_message = copy(message)
            learning_message.raw_message = MessageSequence([TextComponent(text)] if text else [])
            learning_message.processed_plain_text = text
            learning_messages.append(learning_message)
        return learning_messages

    async def select_expressions(
        self, session_id: str, query: str, candidates: List[dict],
        embed: Callable[[List[str]], Awaitable[List[List[float]]]], count: int,
        *, model_name: str, dimension: int,
    ) -> List[dict]:
        """聚类和 MMR 筛选后仅接受本会话候选编号，不允许筛选模型生成正文。"""
        candidates = [item for item in candidates if item["session_id"] == session_id]
        if not query.strip() or not candidates or count <= 0:
            return []
        if not await self.store.hooks.invoke("expression.select.before_select", session_id=session_id, query=query):
            return []
        texts = [f"情景：{item['situation']}\n风格：{item['style']}" for item in candidates]
        key = (session_id, model_name, dimension)
        snapshot = self._indexes.get(key)
        if snapshot is None or snapshot.texts != texts:
            vectors = dict(zip(snapshot.texts, snapshot.vectors, strict=True)) if snapshot is not None else {}
            missing = list(dict.fromkeys(text for text in texts if text not in vectors))
            for start in range(0, len(missing), 16):
                batch = missing[start:start + 16]
                vectors.update(zip(batch, await embed(batch), strict=True))
            snapshot = await run_sync_work(ExpressionVectorIndex, texts, [vectors[text] for text in texts])
        self._indexes[key] = snapshot
        self._indexes.move_to_end(key)
        while len(self._indexes) > 1 and sum(len(item.texts) for item in self._indexes.values()) > 4096:
            self._indexes.popitem(last=False)
        query_vector, = await embed([query])
        indices = await run_sync_work(
            snapshot.select_candidates, query_vector, global_config.expression.expression_vector_candidate_pool_size,
        )
        candidates = [candidates[index] for index in indices]
        candidate_lines = [
            f"{candidate['id']}: 情景={candidate['situation']} | 风格={candidate['style']}"
            for candidate in candidates
        ]

        prompt = load_prompt("maisaka_expression_selector", max_selected=str(count), candidates="\n".join(candidate_lines))
        raw_response = await self.provider(query, system_prompt=prompt)
        if not raw_response.strip():
            return []
        try:
            parsed_result = parse_llm_json(raw_response)
        except Exception:
            logger.warning(f"表达方式选择结果解析失败: {raw_response!r}")
            return []

        raw_selected_ids = parsed_result.get("selected_ids", []) if isinstance(parsed_result, dict) else []
        if not isinstance(raw_selected_ids, list):
            return []

        candidate_map = {
            candidate["id"]: candidate
            for candidate in candidates
            if isinstance(candidate.get("id"), int)
        }
        selected_ids: List[int] = []
        for candidate_id in raw_selected_ids:
            if type(candidate_id) is not int:
                continue
            if candidate_id not in candidate_map or candidate_id in selected_ids:
                continue
            selected_ids.append(candidate_id)
            if len(selected_ids) >= count:
                break
        if not await self.store.hooks.invoke("expression.select.after_selection", session_id=session_id, ids=selected_ids):
            return []
        return [candidate_map[key] for key in selected_ids]

    async def learn(
        self, session_id: str, messages: List[SessionMessage], reflect: bool = True
    ) -> "ExpressionReport":
        """从一批已确认来源的纯文字消息里学习，返回本批的计数。"""

        return await self._run_learning_batch(messages, learning_session_id=session_id, reflect=reflect)

    async def _run_learning_batch(
        self,
        pending_messages: List[SessionMessage],
        *,
        learning_session_id: str,
        reflect: bool = True,
    ) -> ExpressionReport:
        """执行表达学习批次，对齐上游 `_run_learning_batch()`。"""

        report = ExpressionReport()
        prepared_messages = self._prepare_learning_messages(pending_messages, session_id=learning_session_id)

        readable_message = "聊天记录将在后续多条 user message 中给出；请以每条消息中的 id 作为来源行编号。"
        prompt = load_prompt("learn_style", chat_str=readable_message, nickname=global_config.bot.nickname)

        try:
            learning_messages = await self._build_multi_learning_messages(prepared_messages, prompt)
            if not learning_messages:
                self.learning_status, self.learning_detail = "no_results", "没有可学习的文字正文"
                return report
            response = await generate_response_with_context(self.provider, learning_messages)
        except Exception as e:
            logger.error(f"学习表达方式失败: {e}")
            return report

        expressions: List[Tuple[str, str, str]]
        expressions, _ = parse_expression_response(response)
        report.parsed = len(expressions)
        # 上游在 20 条以上时整批丢弃并记一条日志：这种量只能是模型没按格式答，
        # 从中挑前 N 条会把噪声学进库。
        if len(expressions) > MAX_CANDIDATES:
            report.over_limit = True
            self.learning_status = "no_results"
            self.learning_detail = f"模型返回 {len(expressions)} 条表达，超过单批 {MAX_CANDIDATES} 条限制"
            logger.info(
                f"[MaiBot] 表达候选 {len(expressions)} 条超过单批上限 "
                f"{MAX_CANDIDATES}，整批丢弃 | {learning_session_id}"
            )
            expressions = []

        if not await self.store.hooks.invoke(
            "expression.learn.after_extract",
            session_id=learning_session_id,
            items=[
                {"situation": situation, "style": style, "source_id": source_id}
                for situation, style, source_id in expressions
            ],
        ):
            self.learning_status = "skipped"
            return report
        if not expressions:
            logger.info("没有可学习的表达方式")
            if not self.learning_detail:
                self.learning_status, self.learning_detail = "no_results", "模型未提取出表达候选"
            return report

        learnt_expressions = self._filter_expressions(expressions, prepared_messages)
        items = [{"situation": situation, "style": style} for situation, style in dict.fromkeys(learnt_expressions)]
        report.passed = len(items)
        if not items:
            logger.info("没有可学习的表达方式通过过滤")
            self.learning_status = "no_results"
            self.learning_detail = f"{len(expressions)} 条表达候选均未通过内容或来源校验"
            return report

        learnt_expressions_str = "\n".join(f"{item['situation']}->{item['style']}" for item in items)
        expression_log_title = "待优化的表达方式" if reflect else "学习到的表达"
        logger.debug(f"[{learning_session_id}] {expression_log_title}：\n{learnt_expressions_str}")

        # 自检只影响 `modified_by`，不影响 `checked`。对齐上游 `modified_by` 可空枚举。
        modified_by = "ai" if reflect else None
        for item in items:
            if not await self.store.hooks.invoke(
                "expression.learn.before_upsert", session_id=learning_session_id, item=item
            ):
                continue
            if reflect and not await self._check_expression_before_upsert(
                item["situation"], item["style"], session_id=learning_session_id,
            ):
                report.rejected += 1
                continue
            created = await self._upsert_expression_to_db(
                item["situation"],
                item["style"],
                session_id=learning_session_id,
                modified_by=modified_by,
            )
            if created:
                report.new += 1
            report.written += 1

        logger.info(
            f"[{learning_session_id}] 表达学习完成 候选={len(items)} 写入={report.written}"
        )
        self.learning_status = "completed" if report.written else "no_results"
        self.learning_detail = (
            f"写入 {report.written} 条表达"
            if report.written
            else f"{len(items)} 条有效候选均被写入 Hook 或审核阻止"
        )
        return report

    async def _build_multi_learning_messages(
        self,
        messages: List["SessionMessage"],
        system_prompt: str,
    ) -> List[ContextItem]:
        """从已准备的纯文字副本构造学习请求，不触发识图或其他消息处理。"""

        learning_messages = [
            ContextItemBuilder()
            .set_role(RoleType.System)
            .add_text_content(
                f"{system_prompt}\n\n"
                "注意：聊天记录会在后续多条 user message 中给出。每条消息内的 id "
                "是本轮学习的来源编号；speaker=SELF 的消息只作为上下文，不要从 SELF 的发言中学习。"
            )
            .build()
        ]

        has_user_message = False
        for index, message in enumerate(messages, start=1):
            user_info = message.message_info.user_info
            speaker_name = user_info.user_cardname or user_info.user_nickname or "未知用户"
            speaker_kind = "SELF" if message.is_bot or message.sender_id == message.bot_user_id else "USER"
            content = message.processed_plain_text.strip()
            if not content:
                # 跳过空素材但保留原始编号，避免后置来源过滤对应到其他消息。
                continue
            if any(
                user.platform == message.platform and user.user_id == user_info.user_id
                for user in global_config.expression.learning_blacklist
            ):
                continue
            if speaker_kind == "USER":
                has_user_message = True
            learning_messages.append(
                ContextItemBuilder()
                .set_role(RoleType.User)
                .add_text_content(
                    "\n".join(
                        [
                            f"[id:{index}]",
                            f"[speaker:{speaker_kind}]",
                            f"[name:{speaker_name}]",
                            "[content]",
                            content,
                        ]
                    )
                )
                .build()
            )

        if not has_user_message:
            return []
        learning_messages.append(
            ContextItemBuilder().set_role(RoleType.User).add_text_content("请根据以上聊天消息输出 JSON。").build()
        )
        return learning_messages

    # ====== 过滤方法 ======
    def _filter_expressions(
        self,
        expressions: List[Tuple[str, str, str]],
        messages: List["SessionMessage"],
    ) -> List[Tuple[str, str]]:
        """
        过滤表达方式，移除不符合条件的条目

        Args:
            expressions: 表达方式列表，每个元素是 (situation, style, source_id)

        Returns:
            过滤后的表达方式列表，每个元素是 (situation, style)
        """
        filtered_expressions: List[Tuple[str, str]] = []

        # 准备机器人名称集合（用于过滤 style 与机器人名称重复的表达）
        banned_names: Set[str] = set()
        bot_nickname = global_config.bot.nickname
        if bot_nickname:
            banned_names.add(bot_nickname)
        alias_names = global_config.bot.alias_names
        for alias in alias_names:
            if alias_stripped := alias.strip():
                banned_names.add(alias_stripped)
        banned_casefold = {name.casefold() for name in banned_names if name}

        for situation, style, source_id in expressions:
            source_id_str = source_id.strip()
            if not source_id_str.isdecimal():
                continue  # 无效的来源行编号，跳过
            line_index = int(source_id_str) - 1  # 多 message 构造时的 id 从 1 开始
            if line_index < 0 or line_index >= len(messages):
                continue  # 超出范围，跳过
            # 当前行的原始消息
            current_msg = messages[line_index]
            # 过滤掉从 bot 自己发言中提取到的表达方式
            if current_msg.is_bot or current_msg.sender_id == current_msg.bot_user_id:
                continue
            # 按真实来源消息匹配黑名单，保留其他消息的学习及上下文。
            if any(
                user.platform == current_msg.platform
                and user.user_id == current_msg.message_info.user_info.user_id
                for user in global_config.expression.learning_blacklist
            ):
                continue
            # 过滤掉无上下文的表达方式
            context = current_msg.processed_plain_text.strip()
            if not context:
                continue
            # 过滤掉包含 SELF 的内容（不学习）
            # 过滤掉 style 与机器人名称/昵称重复的表达
            normalized_style = normalize_expression_style_for_learning(style)
            if not normalized_style:
                logger.debug(f"跳过清洗后为空的表达方式：situation={situation}, style={style}, source_id={source_id}")
                continue
            if "SELF" in situation or "SELF" in normalized_style or "SELF" in context:
                logger.debug(f"跳过包含 SELF 的表达方式：situation={situation}, style={style}, source_id={source_id}")
                continue
            if normalized_style and normalized_style.casefold() in banned_casefold:
                logger.debug(
                    f"跳过 style 与机器人名称重复的表达方式：situation={situation}, style={style}, source_id={source_id}"
                )
                continue
            # 过滤掉包含 "[表情" 的内容
            if "[表情包" in situation or "[表情包" in normalized_style or "[表情包" in context:
                logger.debug(f"跳过包含表情标记的表达方式：situation={situation}, style={style}, source_id={source_id}")
                continue
            # 过滤掉包含 "[图片" 的内容
            if "[图片" in situation or "[图片" in normalized_style or "[图片" in context:
                logger.debug(f"跳过包含图片标记的表达方式：situation={situation}, style={style}, source_id={source_id}")
                continue

            filtered_expressions.append((situation, normalized_style))

        return filtered_expressions

    # ====== DB 操作相关 ======
    def _find_similar_expression(
        self,
        situation: str,
        style: str,
        *,
        session_id: str,
    ) -> Optional[Tuple[dict, float]]:
        """在当前会话表达记录中查找完全一致的表达方式，对齐上游 `_find_similar_expression()`。"""

        normalized_situation = situation.strip()
        normalized_style = normalize_expression_style_for_learning(style)
        if not normalized_situation or not normalized_style:
            return None
        for row in self.store.list_expressions(session_id):
            if normalize_expression_style_for_learning(str(row.get("style") or "")) != normalized_style:
                continue
            if str(row.get("situation") or "").strip() == normalized_situation:
                return row, 1.0
        return None

    async def _upsert_expression_to_db(
        self,
        situation: str,
        style: str,
        *,
        session_id: str,
        checked: bool = False,
        modified_by: Optional[str] = None,
    ) -> bool:
        """将表达方式写入数据库，存在时加权更新，不存在时新增；返回是否为新增行。"""

        del checked  # `checked` 仅由人工审核维护，AI 学习保持 False
        return bool(
            self.store.upsert_expression(
                session_id,
                situation,
                style,
                modified_by=modified_by,
            )
        )

    async def _check_expression_before_upsert(
        self,
        situation: str,
        style: str,
        *,
        session_id: str,
    ) -> bool:
        """在表达方式写入数据库前执行 AI 审核，只有通过时才允许写入。"""

        suitable, reason, error = await check_expression_suitability(
            self.provider, situation, style,
        )
        if error:
            self.store.append_ai_review_log(
                session_id=session_id,
                situation=situation,
                style=style,
                passed=False,
                reason=reason or error,
                source="learn_before_upsert",
                error=error,
            )
            logger.error(f"检查表达方式时发生错误: {error}")
            return False

        self.store.append_ai_review_log(
            session_id=session_id,
            situation=situation,
            style=style,
            passed=suitable,
            reason=reason,
            source="learn_before_upsert",
        )

        status = "通过" if suitable else "不通过"
        logger.debug(
            f"表达检查{status} 场景={situation!r} 表达={style!r} 原因={reason or '无'}"
        )
        return suitable
