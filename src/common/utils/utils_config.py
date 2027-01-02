"""会话级规则的读取：额外提示词、发言频率覆盖与私聊暂停。

上游通过 chat_manager 查聊天流；插件解析完整 unified_msg_origin，
规则可指定完整会话、群号、用户 ID 或 *。裸 ID 匹配同号目标；
完整 UMO 还要校验平台与类型。学习名单独立在 utils_learning.py。
"""

from typing import Iterator, List, Optional, Tuple
import time

from ...config.config import global_config, parse_session_id
from ...config.official_configs import PrivateReplyPauseRule, TalkRulesItem
from ..logger import get_logger

logger = get_logger("utils_config")


class ChatConfigUtils:
    """按会话查询提示词、发言频率与私聊暂停状态。"""

    @staticmethod
    def _iter_matching_chat_prompts(session_id: str, is_group_chat: Optional[bool]) -> Iterator[str]:
        chat_stream_platform, chat_stream_target_id, chat_type = parse_session_id(session_id)
        for chat_prompt_item in global_config.chat.reply_style.chat_prompts:
            platform = chat_prompt_item.platform.strip()
            item_id = chat_prompt_item.item_id.strip()
            rule_type = chat_prompt_item.rule_type.strip()
            prompt_content = chat_prompt_item.prompt.strip()
            if not item_id or not prompt_content:
                continue
            # 裸目标和 * 不限制会话类型，完整 UMO 必须同时匹配平台和类型。
            if rule_type and chat_type and rule_type != chat_type:
                continue
            if rule_type and is_group_chat is not None and (rule_type == "group") != is_group_chat:
                continue
            if platform not in {"", "*", chat_stream_platform}:
                continue
            if item_id == "*" or chat_stream_target_id == item_id:
                yield prompt_content

    @staticmethod
    def get_chat_prompt_for_chat(session_id: str, is_group_chat: Optional[bool] = None) -> str:
        """根据聊天流 ID 获取匹配的额外 Prompt，允许同一聊天流配置多条。"""
        prompt_contents = ChatConfigUtils.get_chat_prompts_for_chat(session_id, is_group_chat)
        if not prompt_contents:
            return ""

        logger.debug(f"匹配到 {len(prompt_contents)} 条聊天额外 Prompt: session_id={session_id}")
        return "\n".join(prompt_contents)

    @staticmethod
    def get_chat_prompts_for_chat(session_id: str, is_group_chat: Optional[bool] = None) -> List[str]:
        """根据聊天流 ID 获取匹配的额外 Prompt 列表，允许同一聊天流配置多条。"""
        if not session_id or not global_config.chat.reply_style.chat_prompts:
            return []

        return list(ChatConfigUtils._iter_matching_chat_prompts(session_id, is_group_chat))

    @staticmethod
    def find_private_reply_pause_rule(session_id: Optional[str]) -> Optional[PrivateReplyPauseRule]:
        """只匹配私聊，重复配置时取第一条匹配的规则。"""
        if not session_id:
            return None
        platform, item_id, rule_type = parse_session_id(session_id)
        if rule_type != "private":
            return None
        return next(
            (
                rule
                for rule in global_config.chat.reply_timing.private_reply_pause_rules
                if rule.platform in {"", "*", platform} and rule.item_id in {"", "*", item_id}
            ),
            None,
        )

    @staticmethod
    def is_private_reply_paused(session_id: Optional[str]) -> bool:
        """返回单个私聊覆盖后的暂停状态；没有覆盖时跟随全局开关。"""
        rule = ChatConfigUtils.find_private_reply_pause_rule(session_id)
        return rule.paused if rule is not None else global_config.chat.reply_timing.private_reply_paused

    @staticmethod
    def get_talk_value(session_id: Optional[str], is_group_chat: Optional[bool] = None) -> float:
        """按当前规则组覆盖群聊频率；私聊只取决于暂停状态。"""
        if is_group_chat is None:
            is_group_chat = parse_session_id(session_id)[2] != "private"

        if is_group_chat is False:
            return 0.0 if ChatConfigUtils.is_private_reply_paused(session_id) else 1.0

        reply_timing = global_config.chat.reply_timing
        result = reply_timing.talk_value
        config = reply_timing.talk_rule_groups
        rules = next(group for group in config.groups if group.name == config.active_group).rules
        if not rules:
            return result
        local_time = time.localtime()
        now_min = local_time.tm_hour * 60 + local_time.tm_min

        matched_rules: List[Tuple[TalkRulesItem, int]] = []
        for rule in rules:
            if not rule.enabled or rule.rule_type != "group":
                continue
            target_priority = ChatConfigUtils._talk_rule_target_priority(rule, session_id, is_group_chat)
            if target_priority is None:
                continue
            matched_rules.append((rule, target_priority))

        matched_value = ChatConfigUtils._select_talk_rule_value(matched_rules, now_min)
        if matched_value is not None:
            return matched_value
        return result  # 如果没有任何规则生效，返回默认值

    @staticmethod
    def _talk_rule_target_priority(
        rule: TalkRulesItem, session_id: Optional[str], is_group_chat: Optional[bool],
    ) -> Optional[int]:
        platform, item_id = rule.platform.strip(), rule.item_id.strip()
        if is_group_chat is not None and (rule.rule_type == "group") != is_group_chat:
            return None

        if not platform and not item_id:
            return 1

        has_wildcard = platform == "*" or item_id == "*"
        if not session_id:
            if has_wildcard and (platform in {"", "*"} and item_id in {"", "*"}):
                return 4
            return None

        chat_stream_platform, chat_stream_target_id, chat_type = parse_session_id(session_id)
        if chat_type and rule.rule_type != chat_type:
            return None
        if not chat_stream_target_id:
            return None

        platform_matches = not platform or platform == "*" or chat_stream_platform == platform
        item_matches = not item_id or item_id == "*" or chat_stream_target_id == item_id
        if not platform_matches or not item_matches:
            return None

        if item_id and not has_wildcard:
            return 5
        if has_wildcard:
            return 4
        return 3

    @staticmethod
    def _talk_rule_time_priority(rule_time: str, now_min: int) -> Optional[int]:
        if not rule_time:
            return 1
        if rule_time == "*":
            return 3

        parsed_range = ChatConfigUtils.parse_range(rule_time)
        if not parsed_range:
            return None
        start_min, end_min = parsed_range
        if start_min <= end_min:
            return 2 if start_min <= now_min <= end_min else None
        return 2 if now_min >= start_min or now_min <= end_min else None

    @staticmethod
    def _select_talk_rule_value(rules: List[Tuple[TalkRulesItem, int]], now_min: int) -> Optional[float]:
        selected_priority = (0, 0)
        selected_value: Optional[float] = None

        for rule, target_priority in rules:
            time_priority = ChatConfigUtils._talk_rule_time_priority(rule.time.strip(), now_min)
            if time_priority is None:
                continue
            priority = (target_priority, time_priority)
            if priority <= selected_priority:
                continue
            selected_priority = priority
            selected_value = rule.value

        return selected_value

    @staticmethod
    def parse_range(range_str: str) -> Optional[Tuple[int, int]]:
        """解析 "HH:MM-HH:MM" 到 (start_min, end_min)。"""
        try:
            start_str, end_str = [s.strip() for s in range_str.split("-")]
            sh, sm = [int(x) for x in start_str.split(":")]
            eh, em = [int(x) for x in end_str.split(":")]
            return sh * 60 + sm, eh * 60 + em
        except ValueError:
            return None
