"""消息过滤与关键词反应。

对应 MaiBot 的两段配置：

- `[message_receive]` 的 `ban_words` / `ban_msgs_regex`：命中即丢弃消息；
- `[[keyword_reaction]]` 的 `keyword_rules` / `regex_rules`：命中后给回复追加
  一段反应提示，作为生成回复的指令。

消息正文按组件序列存入 mai_messages；AstrBot 消息链的转换由事件入口处理。
正则非法时记 warning 并跳过该条，避免单条配置阻止插件加载。
"""

from typing import Optional, Tuple
import ormsgpack as msgpack
import re

from ..data_models.message_component_data_model import MessageSequence
from ..logger import get_logger

logger = get_logger("common_utils_message")

_SEPARATORS = ("|", "｜")


def _lines(raw) -> list[str]:
    """把 list 或换行分隔的文本统一成非空行列表。"""
    if isinstance(raw, (list, tuple)):
        return [str(item).strip() for item in raw if str(item).strip()]
    return [line.strip() for line in str(raw or "").splitlines() if line.strip()]


def _split_rule(line: str) -> tuple[str, str]:
    """把一行规则拆成「匹配部分 | 动作部分」。

    缺分隔符的行整行视为匹配部分：关键词规则缺 reaction 时不应悄悄生效，
    由调用方判定为空动作后丢弃。
    """
    for separator in _SEPARATORS:
        if separator in line:
            head, tail = line.split(separator, 1)
            return head.strip(), tail.strip()
    return line.strip(), ""


def _compile(pattern: str, source: str) -> re.Pattern | None:
    try:
        return re.compile(pattern)
    except re.error as e:
        logger.warning(f"[MaiBot] 忽略非法正则（{source}）: {pattern} —— {e}")
        return None


class MessageUtils:
    @staticmethod
    def from_db_record_msg_to_MaiSeq(raw_content: bytes) -> MessageSequence:
        unpacked_data = msgpack.unpackb(raw_content)
        return MessageSequence.from_dict(unpacked_data)

    @staticmethod
    def from_MaiSeq_to_db_record_msg(msg: MessageSequence) -> bytes:
        dict_representation = msg.to_dict()
        return msgpack.packb(dict_representation)


class MessageFilter:
    """消息丢弃与关键词反应。

    配置在 `reload_settings()` 时整体重建，因此这里不做增量更新。
    """

    def __init__(self, config: dict):
        self.config = config
        self._ban_regex: list[re.Pattern] = []
        self._keyword_rules: list[tuple[list[str], str]] = []
        self._regex_rules: list[tuple[re.Pattern, str]] = []
        self._rebuild()

    def _rebuild(self) -> None:
        for pattern in _lines(self.config.get("features_ban_msgs_regex")):
            compiled = _compile(pattern, "ban_msgs_regex")
            if compiled is not None:
                self._ban_regex.append(compiled)

        self._keyword_rules = []
        for line in _lines(self.config.get("features_keyword_rules")):
            head, reaction = _split_rule(line)
            keywords = [word.strip() for word in head.replace("，", ",").split(",")]
            keywords = [word for word in keywords if word]
            if not keywords or not reaction:
                continue
            self._keyword_rules.append((keywords, reaction))

        self._regex_rules = []
        for line in _lines(self.config.get("features_regex_rules")):
            head, reaction = _split_rule(line)
            if not head or not reaction:
                continue
            compiled = _compile(head, "regex_rules")
            if compiled is not None:
                self._regex_rules.append((compiled, reaction))

    # ========== 丢弃 ==========

    def check_ban_words(self, text: str) -> Tuple[bool, Optional[str]]:
        """检查消息是否包含过滤词

        Args:
            text: 待检查的文本

        Returns:
            是否包含过滤词以及命中的词
        """
        if not text:
            return False, None
        return next(
            ((True, word) for word in _lines(self.config.get("features_ban_words")) if word in text),
            (False, None),
        )

    def check_ban_regex(self, text: str) -> Tuple[bool, Optional[str]]:
        """检查消息是否匹配过滤正则表达式

        Args:
            text: 待检查的文本

        Returns:
            是否匹配过滤正则以及命中的规则
        """
        # 检查text是否为None或空字符串
        if not text:
            return False, None
        return next(
            ((True, pattern.pattern) for pattern in self._ban_regex if pattern.search(text)),
            (False, None),
        )

    # ========== 关键词反应 ==========

    def reaction(self, text: str) -> str:
        """返回命中规则拼成的反应提示段；未命中返回空串。

        输出与上游 `build_reaction_prompt()` 一致：同一段标题 + 逐条 `- 反应`，
        让模型清楚这是「本次回复的额外要求」而不是聊天内容。正则规则命中时把
        反应提示里的 `[分组名]` 替换成对应捕获组，与上游
        `_replace_capture_groups()` 同义。
        """
        text = text or ""
        if not text:
            return ""
        hits: list[str] = []
        for keywords, reaction in self._keyword_rules:
            if any(word in text for word in keywords) and reaction not in hits:
                hits.append(reaction)
        for pattern, reaction in self._regex_rules:
            match = pattern.search(text)
            if match is None:
                continue
            rendered = reaction
            for group_name, group_value in match.groupdict().items():
                rendered = rendered.replace(f"[{group_name}]", group_value or "")
            if rendered not in hits:
                hits.append(rendered)
        if not hits:
            return ""
        lines = "\n".join(f"- {hit}" for hit in hits)
        return (
            "【关键词反应】\n"
            "最新消息命中了预设反应规则，请在回复时优先参考以下要求：\n"
            f"{lines}"
        )
