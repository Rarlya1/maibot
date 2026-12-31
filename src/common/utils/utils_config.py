"""会话级规则的读取：额外提示词、发言频率覆盖与私聊暂停。

对齐上游 `src/common/utils/utils_config.py::ChatConfigUtils`：函数名、参数与
判定顺序逐项照搬，配置形状也一致（`ExtraPromptItem` / `TalkRulesItem` /
`PrivateReplyPauseRule` 三个结构化条目），因此内部逻辑可以按上游读。

与上游的唯一差别在**会话类型的来源**：上游用 `chat_manager` 按 `session_id`
反查 `BotChatSession` 拿到 `platform` / `group_id` / `user_id`；插件的
`session_id` 本身就是 `unified_msg_origin`（`qq:GroupMessage:12345`），平台与
聊天 ID 都在里面，因此直接拆串，不必反查。

通配：插件允许把 `platform` 或 `item_id` 写成 `*`（上游配置界面里没有这种
形态，是插件为「一行规则管全部会话」保留的能力）。`*` 与留空都视为「任意」，
不影响上游那套优先级口径。

学习名单由插件自有实现，见 `utils_learning.py`：上游把它放在同一个文件的
`ChatConfigUtils.find_learning_config_item()`，但插件的学习开关是「竖线分隔
行」文本，不是上游的结构化条目，独立成模块更好读。
"""

import time
from typing import Iterator, List, Optional, Tuple

from ...config.config import global_config
from ...config.official_configs import (
    ExtraPromptItem,
    PrivateReplyPauseRule,
    TalkRulesItem,
)


def _session_parts(session_id: Optional[str]) -> Tuple[str, str, str]:
    """把 umo 拆成 `(platform, item_id, rule_type)`。

    `qq:GroupMessage:12345` → `("qq", "12345", "group")`。取不到三段时整段当
    `item_id`，平台与类型留空。
    """
    parts = str(session_id or "").split(":")
    if len(parts) < 3:
        return "", str(session_id or "").strip(), ""
    platform = parts[0].strip()
    message_type = parts[1].strip().lower()
    item_id = parts[-1].strip()
    if message_type in ("group", "groupmessage"):
        return platform, item_id, "group"
    if message_type in ("private", "friendmessage"):
        return platform, item_id, "private"
    return platform, item_id, ""


def _wildcard(value: str) -> bool:
    """配置里写 `*` 或留空都表示「任意」。"""
    return not value or value == "*"


class ChatConfigUtils:
    """按会话查询提示词、发言频率与私聊暂停状态。"""

    # ========== 额外提示词 ==========

    @staticmethod
    def _iter_matching_chat_prompts(
        session_id: str, is_group_chat: Optional[bool]
    ) -> Iterator[str]:
        platform, item_id, rule_type = _session_parts(session_id)
        for item in global_config.chat.reply_style.chat_prompts:
            if not isinstance(item, ExtraPromptItem):
                continue
            rule_platform = str(item.platform or "").strip()
            rule_item_id = str(item.item_id or "").strip()
            prompt_content = str(item.prompt or "").strip()
            if not prompt_content:
                continue
            if item.rule_type == "group":
                config_is_group = True
            elif item.rule_type == "private":
                config_is_group = False
            else:
                continue
            if is_group_chat is not None and config_is_group != is_group_chat:
                continue
            if not _wildcard(rule_platform) and rule_platform != platform:
                continue
            if not _wildcard(rule_item_id) and rule_item_id != item_id:
                continue
            if rule_type and item.rule_type != rule_type:
                continue
            yield prompt_content

    @staticmethod
    def get_chat_prompts_for_chat(
        session_id: str, is_group_chat: Optional[bool] = None
    ) -> List[str]:
        """该会话命中的额外要求，按配置顺序。"""
        if not session_id:
            return []
        if not global_config.chat.reply_style.chat_prompts:
            return []
        return list(ChatConfigUtils._iter_matching_chat_prompts(session_id, is_group_chat))

    @staticmethod
    def get_chat_prompt_for_chat(
        session_id: str, is_group_chat: Optional[bool] = None
    ) -> str:
        """该会话追加的额外要求；多条命中按配置顺序拼接。"""
        prompts = ChatConfigUtils.get_chat_prompts_for_chat(session_id, is_group_chat)
        return "\n".join(prompts) if prompts else ""

    # ========== 发言频率 ==========

    @staticmethod
    def parse_range(range_str: str) -> Optional[Tuple[int, int]]:
        """解析 "HH:MM-HH:MM" 到 `(start_min, end_min)`。"""
        try:
            start_text, end_text = [part.strip() for part in range_str.split("-")]
            start_hour, start_minute = [int(part) for part in start_text.split(":")]
            end_hour, end_minute = [int(part) for part in end_text.split(":")]
        except (AttributeError, TypeError, ValueError):
            return None
        return start_hour * 60 + start_minute, end_hour * 60 + end_minute

    @staticmethod
    def _talk_rule_time_priority(rule_time: str, now_min: int) -> Optional[int]:
        """时段优先级；未命中返回 None。

        时段留空记 1，`*` 记 3，具体区间记 2——`*` 比留空更具体，因此同目标下
        `*` 优先。区间取闭区间，跨夜区间拆成两段判断。
        """
        rule_time = str(rule_time or "").strip()
        if not rule_time:
            return 1
        if rule_time == "*":
            return 3
        parsed_range = ChatConfigUtils.parse_range(rule_time)
        if parsed_range is None:
            return None
        start_min, end_min = parsed_range
        if start_min <= end_min:
            return 2 if start_min <= now_min <= end_min else None
        return 2 if now_min >= start_min or now_min <= end_min else None

    @staticmethod
    def _talk_rule_target_priority(
        rule: TalkRulesItem, session_id: str, is_group_chat: Optional[bool]
    ) -> Optional[int]:
        """规则目标的优先级；不适用于本会话时返回 None。

        目标留空（或 `*`）记 4，精确 ID 记 5。上游中间还有 3（只填平台），
        插件按「平台命中、聊天 ID 留空」表达同一种规则，因此保留 3 这一档。
        """
        platform, item_id, rule_type = _session_parts(session_id)
        if is_group_chat is not None:
            config_is_group = rule.rule_type == "group"
            if config_is_group != is_group_chat:
                return None
        elif rule_type and rule.rule_type != rule_type:
            return None
        rule_platform = str(rule.platform or "").strip()
        rule_item_id = str(rule.item_id or "").strip()
        platform_match = _wildcard(rule_platform) or rule_platform == platform
        if not platform_match:
            return None
        if _wildcard(rule_item_id):
            # 平台明确、聊天 ID 留空：比「全留空」更具体
            return 3 if not _wildcard(rule_platform) else 4
        return 5 if rule_item_id == item_id else None

    @staticmethod
    def _select_talk_rule_value(
        rules: List[Tuple[TalkRulesItem, int]], now_min: int
    ) -> Optional[float]:
        """逐条比较 `(目标优先级, 时段优先级)` 取最大的一条。"""
        selected_priority = (0, 0)
        selected_value: Optional[float] = None
        for rule, target_priority in rules:
            time_priority = ChatConfigUtils._talk_rule_time_priority(rule.time, now_min)
            if time_priority is None:
                continue
            priority = (target_priority, time_priority)
            if priority <= selected_priority:
                continue
            selected_priority = priority
            selected_value = float(rule.value)
        return selected_value

    @staticmethod
    def get_talk_value(
        session_id: Optional[str], is_group_chat: Optional[bool] = None
    ) -> float:
        """按规则组覆盖发言频率，未命中任何规则时用默认值。

        私聊恒为 `1.0`（暂停时 `0.0`），与上游同函数的分支一致：私聊每条消息
        都是对机器人说的，`talk_value` 是群聊的参与度旋钮。
        """
        if is_group_chat is None:
            is_group_chat = _session_parts(session_id)[2] != "private"
        if is_group_chat is False:
            return 0.0 if ChatConfigUtils.is_private_reply_paused(session_id) else 1.0

        reply_timing = global_config.chat.reply_timing
        result = float(reply_timing.talk_value)
        rules = [
            rule
            for group in reply_timing.talk_rule_groups.groups
            for rule in group.rules
        ]
        if not rules:
            return result
        local_time = time.localtime()
        now_min = local_time.tm_hour * 60 + local_time.tm_min

        matched_rules: List[Tuple[TalkRulesItem, int]] = []
        for rule in rules:
            if not rule.enabled or rule.rule_type != "group":
                continue
            target_priority = ChatConfigUtils._talk_rule_target_priority(
                rule, session_id or "", is_group_chat
            )
            if target_priority is None:
                continue
            matched_rules.append((rule, target_priority))

        matched_value = ChatConfigUtils._select_talk_rule_value(matched_rules, now_min)
        if matched_value is not None:
            return matched_value
        return result

    # ========== 私聊暂停 ==========

    @staticmethod
    def find_private_reply_pause_rule(
        session_id: Optional[str],
    ) -> Optional[PrivateReplyPauseRule]:
        """该私聊是否被规则覆盖；未覆盖返回 None。

        只匹配私聊，且取**第一条**命中的规则，对齐上游的 `next(...)`：写了两条
        互相矛盾的规则时，先写的那条生效。
        """
        if not session_id:
            return None
        platform, item_id, rule_type = _session_parts(session_id)
        if rule_type != "private":
            return None
        for rule in global_config.chat.reply_timing.private_reply_pause_rules:
            rule_platform = str(rule.platform or "").strip()
            rule_item_id = str(rule.item_id or "").strip()
            if not _wildcard(rule_platform) and rule_platform != platform:
                continue
            if not _wildcard(rule_item_id) and rule_item_id != item_id:
                continue
            return rule
        return None

    @staticmethod
    def is_private_reply_paused(session_id: Optional[str]) -> bool:
        """返回单个私聊覆盖后的暂停状态；没有覆盖时跟随全局开关。"""
        rule = ChatConfigUtils.find_private_reply_pause_rule(session_id)
        if rule is not None:
            return rule.paused
        return bool(global_config.chat.reply_timing.private_reply_paused)
