"""从真实会话消息中抽取黑话候选，按来源行登记上下文证据。"""

from dataclasses import dataclass
from html import escape
from typing import Awaitable, Callable, List, Sequence, Set, Tuple
import re

from ...astrbot_compat.adapters.learning import generate_response_with_context
from ..chat.message_receive.message import SessionMessage
from ..common.logger import get_logger
from ..common.prompt_i18n import load_prompt
from ..config.config import global_config
from ..llm_models.payload_content.context_item import ContextItem, ContextItemBuilder, RoleType
from ..maisaka.jargon_context_matcher import is_jargon_reference_text
from ..storage import MemoryStore

from .expression_utils import is_single_char_jargon, parse_jargon_response
from .jargon_miner import JargonEntry, JargonEvidenceMessageGroup, JargonMiner, JargonReport
from .learning_text import extract_learning_text


logger = get_logger("jargon_learner")
MESSAGE_OPEN_TAG_PATTERN = re.compile(r"^<message\b(?P<attrs>[^>]*)>", re.IGNORECASE | re.DOTALL)


def _is_learnable_session_message(message: "SessionMessage") -> bool:
    return (
        not message.is_bot
        and message.sender_id != message.bot_user_id
        and not message.is_notify
    )


@dataclass(frozen=True)
class JargonLearningSourceItem:
    """关联真实消息的学习正文，身份、时间和归属只从原始消息读取。"""

    original_message: "SessionMessage"
    content: str

    def __post_init__(self) -> None:
        if self.original_message is None:
            raise TypeError("黑话学习素材必须关联原始消息")
        message = self.original_message
        if not all(value.strip() for value in (message.platform, message.message_id, message.session_id)):
            raise ValueError("黑话学习原始消息必须具有平台、消息编号和真实会话归属")


class JargonLearner:
    """候选词条挖掘与来源校验。"""

    def __init__(self, store: MemoryStore, provider: Callable[..., Awaitable[str]]) -> None:
        self.store = store
        self.provider = provider
        self.jargon_miner = JargonMiner(store)

    async def learn(self, session_id: str, messages: List[SessionMessage]) -> "JargonReport":
        """挖候选词条并登记，返回本批的计数。

        含义推断按门槛另算：本批只有跨过阈值的词条才调模型。已学过的词条
        不在这里排除——上游对已存在的词条照样把出现次数加一，它决定下一次
        推断的时机，排除掉就永远等不到第二次机会。
        """
        report = JargonReport()
        source_items: List[JargonLearningSourceItem] = []
        seen_message_ids: Set[str] = set()
        for original_message in messages:
            if original_message.session_id != session_id or not _is_learnable_session_message(original_message):
                continue
            message_id = original_message.message_id
            if message_id in seen_message_ids:
                continue
            if any(
                user.platform == original_message.platform and user.user_id == original_message.sender_id
                for user in global_config.jargon.learning_blacklist
            ):
                continue
            seen_message_ids.add(message_id)
            body = extract_learning_text(original_message.raw_message)
            if not body or is_jargon_reference_text(body):
                continue
            source_items.append(JargonLearningSourceItem(original_message, body))

        if not source_items:
            logger.debug("没有可用于黑话学习的消息素材")
            return report

        readable_message = "聊天上下文将在后续多条 user message 中给出；请以每条消息中的 id 作为来源行编号。"
        prompt = load_prompt("learn_jargon", chat_str=readable_message, nickname=global_config.bot.nickname)

        try:
            learning_messages = self._build_multi_learning_messages(source_items, prompt)
            response = await generate_response_with_context(self.provider, learning_messages)
        except Exception as e:
            logger.error(f"学习黑话失败: {e}")
            return report

        jargon_entries = parse_jargon_response(response)
        report.parsed = len(jargon_entries)
        jargon_miner = self.jargon_miner
        cached_jargon_entries = self._check_cached_jargons_in_messages(source_items, jargon_miner)
        if cached_jargon_entries:
            existing_contents = {content for content, _ in jargon_entries}
            for content, source_id in cached_jargon_entries:
                if content in existing_contents:
                    continue
                jargon_entries.append((content, source_id))
                existing_contents.add(content)
                logger.info(f"从缓存中找到黑话: {content}")

        if not jargon_entries:
            logger.info("没有可学习的黑话")
            return report

        await self._process_jargon_entries(jargon_entries, source_items, jargon_miner, report=report)
        return report

    @staticmethod
    def _build_learning_source_content(source_id: int, source_item: JargonLearningSourceItem) -> str:
        """来源元信息只从真实消息生成，不接受素材文本声明的身份与会话。"""
        original = source_item.original_message
        user_info = original.message_info.user_info
        user_name = escape(user_info.user_nickname or user_info.user_id, quote=True)
        prefix = f'<message id="{source_id}" user="{user_name}">\n'
        body = MESSAGE_OPEN_TAG_PATTERN.sub("", source_item.content.strip(), count=1).strip()
        return prefix + body

    def _build_multi_learning_messages(
        self,
        source_items: Sequence[JargonLearningSourceItem],
        system_prompt: str,
    ) -> List[ContextItem]:
        """构造黑话学习使用的多 message 请求。"""

        learning_messages = [
            ContextItemBuilder()
            .set_role(RoleType.System)
            .add_text_content(
                f"{system_prompt}\n\n"
                "注意：聊天上下文会在后续多条 user message 中给出。真实聊天消息会带有 "
                '<message id="..."> 属性，id 是本轮学习的来源编号。'
            )
            .build()
        ]

        for index, source_item in enumerate(source_items, start=1):
            learning_messages.append(
                ContextItemBuilder()
                .set_role(RoleType.User)
                .add_text_content(self._build_learning_source_content(index, source_item))
                .build()
            )

        learning_messages.append(
            ContextItemBuilder().set_role(RoleType.User).add_text_content("请根据以上聊天消息输出 JSON。").build()
        )
        return learning_messages

    @staticmethod
    def _log_jargon_update_process(
        *,
        status: str,
        session_id: str,
        source_items: Sequence[JargonLearningSourceItem],
        parsed_entries: Sequence[Tuple[str, str]],
        accepted_entries: Sequence[JargonEntry],
        skipped_entries: Sequence[dict],
        saved: int,
        updated: int,
    ) -> None:
        """记录黑话学习解析到写库的过程摘要。"""

        logger.info(
            f"{session_id} 黑话学习更新过程: "
            f"status={status}, source_items={len(source_items)}, "
            f"parsed={len(parsed_entries)}, accepted={len(accepted_entries)}, "
            f"skipped={len(skipped_entries)}, saved={saved}, updated={updated}"
        )

    def _check_cached_jargons_in_messages(
        self,
        messages: Sequence[JargonLearningSourceItem],
        jargon_miner: JargonMiner,
    ) -> List[Tuple[str, str]]:
        """检查缓存中的黑话是否出现在 messages 中。"""

        cached_jargons = jargon_miner.get_cached_jargons(messages[0].original_message.session_id)
        if not cached_jargons:
            return []

        matched_entries: List[Tuple[str, str]] = []

        for i, msg in enumerate(messages):
            msg_text = msg.content.strip()
            if not msg_text:
                continue

            for jargon in cached_jargons:
                if not jargon or not jargon.strip():
                    continue

                jargon_content = jargon.strip()
                pattern = re.escape(jargon_content)
                if re.search(r"[\u4e00-\u9fff]", jargon_content):
                    search_pattern = pattern
                else:
                    search_pattern = r"\b" + pattern + r"\b"

                if re.search(search_pattern, msg_text, re.IGNORECASE):
                    matched_entries.append((jargon_content, str(i + 1)))

        return matched_entries

    async def _process_jargon_entries(
        self,
        jargon_entries: List[Tuple[str, str]],
        messages: Sequence[JargonLearningSourceItem],
        jargon_miner: JargonMiner,
        *,
        report: JargonReport,
    ) -> None:
        """处理黑话条目，并路由到 JargonMiner。"""

        session_id = messages[0].original_message.session_id
        candidates: List[Tuple[str, int]] = []
        entries: List[JargonEntry] = []
        skipped_entries: List[dict] = []

        for content, source_id in jargon_entries:
            content = content.strip()
            if not content:
                skipped_entries.append({"content": content, "source_id": source_id, "reason": "empty_content"})
                continue

            if "SELF" in content:
                logger.info(f"跳过包含 SELF 的黑话：{content}")
                skipped_entries.append({"content": content, "source_id": source_id, "reason": "contains_self"})
                continue

            bot_nickname = global_config.bot.nickname
            if bot_nickname and bot_nickname in content:
                logger.info(f"跳过包含机器人昵称的黑话：{content}")
                skipped_entries.append({"content": content, "source_id": source_id, "reason": "contains_bot_nickname"})
                continue

            if not source_id.isdecimal():
                logger.warning(f"黑话条目 source_id 无效：content={content}, source_id={source_id}")
                skipped_entries.append({"content": content, "source_id": source_id, "reason": "invalid_source_id"})
                continue

            line_index = int(source_id) - 1
            if line_index < 0 or line_index >= len(messages):
                logger.warning(f"黑话条目 source_id 超出范围：content={content}, source_id={source_id}")
                skipped_entries.append({"content": content, "source_id": source_id, "reason": "source_id_out_of_range"})
                continue

            # 在候选和缓存命中汇合处校验真实来源，配置变更也能作用于待处理批次。
            original_message = messages[line_index].original_message
            if not _is_learnable_session_message(original_message) or any(
                user.platform == original_message.platform
                and user.user_id == original_message.message_info.user_info.user_id
                for user in global_config.jargon.learning_blacklist
            ):
                skipped_entries.append({"content": content, "source_id": source_id, "reason": "excluded_source"})
                continue

            if is_single_char_jargon(content) or content.casefold() not in messages[line_index].content.casefold():
                skipped_entries.append({"content": content, "source_id": source_id, "reason": "invalid_candidate"})
                continue

            candidates.append((content, line_index + 1))

        if candidates and not await self.store.hooks.invoke(
            "jargon.extract.before_persist", session_id=session_id, candidates=list(dict.fromkeys(candidates)),
        ):
            return

        excluded = {(user.platform, user.user_id) for user in global_config.jargon.learning_blacklist}
        for content, source_id in candidates:
            line_index = source_id - 1
            original_message = messages[line_index].original_message
            if (original_message.platform, original_message.sender_id) in excluded:
                continue
            start_idx = max(0, line_index - 3)
            end_idx = min(len(messages), line_index + 4)
            context_items = [
                item for item in messages[start_idx:end_idx]
                if (item.original_message.platform, item.original_message.sender_id) not in excluded
            ]
            evidence_messages: JargonEvidenceMessageGroup = [
                {"platform": item.original_message.platform, "message_id": item.original_message.message_id}
                for item in context_items
            ]

            entries.append(
                {
                    "content": content,
                    "evidence_messages": [evidence_messages],
                }
            )

        if not entries:
            self._log_jargon_update_process(
                status="no_accepted_entries",
                session_id=session_id,
                source_items=messages,
                parsed_entries=jargon_entries,
                accepted_entries=[],
                skipped_entries=skipped_entries,
                saved=0,
                updated=0,
            )
            return

        source_texts = {
            (item.original_message.platform, item.original_message.message_id): item.content
            for item in messages
        }
        await jargon_miner.process_extracted_entries(session_id, entries, source_texts, self.provider, report)
        self._log_jargon_update_process(
            status="persisted" if report.saved + report.updated > 0 else "no_database_change",
            session_id=session_id,
            source_items=messages,
            parsed_entries=jargon_entries,
            accepted_entries=entries,
            skipped_entries=skipped_entries,
            saved=report.saved,
            updated=report.updated,
        )
