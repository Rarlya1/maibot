"""表达与黑话的学习名单、使用名单与学习黑名单。

上游把学习开关放在结构化配置项里（`LearningItem` 的 `learn` / `use` 两个布尔
字段），匹配优先级由 `ChatConfigUtils.find_learning_config_item()` 决定。插件
的配置形态是设置页里的「竖线分隔行」文本，因此单独实现一个解析器，但**优先级
口径逐项照上游**：指定会话 > 平台默认 > 全局默认，命中前者不再看后者。
"""

_SEPARATOR = "|"
_TRUE = ("true", "1", "yes", "是", "on")


def _platform_of(session_id: str) -> str:
    """AstrBot 的 umo 形如 `qq:GroupMessage:123`，首段即平台。"""
    return session_id.split(":", 1)[0].strip() if ":" in session_id else ""


def _chat_type_of(session_id: str) -> str:
    """从 umo 推断会话类型。"""
    lowered = session_id.lower()
    return "private" if "friend" in lowered or "private" in lowered else "group"


def _split_rule_id(rule_id: str, platform: str) -> tuple[str, str]:
    """把单字段规则拆成 (平台, 会话尾号)。

    对齐上游 `LearningItem` 的 `(platform, item_id)` 两字段：`platform` 或
    `item_id` 为 `*`、留空都表示该层级的默认值，两者都空才是全局默认。
    含冒号的完整 umo 取首段为平台、末段为尾号；裸平台名视为平台默认，
    其余裸串视为任意平台下的尾号。
    """
    if not rule_id or rule_id == "*":
        return "", ""
    if ":" in rule_id:
        parts = rule_id.split(":")
        rule_platform, item_id = parts[0].strip(), parts[-1].strip()
        return (
            "" if rule_platform == "*" else rule_platform,
            "" if item_id == "*" else item_id,
        )
    if rule_id == platform:
        return rule_id, ""
    return "", rule_id


def _rows(raw) -> list[list[str]]:
    """把配置拆成字段列表，跳过空行。"""
    if isinstance(raw, str):
        raw = raw.splitlines()
    rows: list[list[str]] = []
    for line in raw or []:
        text = str(line).strip()
        if not text or text.startswith("#"):
            continue
        rows.append([field.strip() for field in text.split(_SEPARATOR)])
    return rows


def _flag(text: str, default: bool = True) -> bool:
    text = (text or "").strip().lower()
    if not text:
        return default
    return text in _TRUE


class LearningScope:
    """表达与黑话的学习/使用名单，以及学习黑名单。"""

    def __init__(self, config: dict):
        self.config = config

    # ========== 名单解析 ==========

    def _item(self, group: str, session_id: str) -> tuple[bool, bool] | None:
        """在 `features_{group}_learning_list` 里找最匹配的一条。"""
        rows = _rows(self.config.get(f"features_{group}_learning_list"))
        if not rows:
            return None

        platform = _platform_of(session_id)
        chat_type = _chat_type_of(session_id)

        # 解析成 (平台, 尾号, 类型, learn, use) 规则集，再按上游口径分三段命中。
        parsed: list[tuple[str, str, str, bool, bool]] = []
        for fields in rows:
            rule_id = fields[0] if len(fields) > 0 else ""
            # 字段个数决定后两位是 learn/use 还是 (类型, learn, use)
            if len(fields) >= 4:
                rule_type, learn_text, use_text = fields[1], fields[2], fields[3]
            elif len(fields) == 3:
                rule_type, learn_text, use_text = "", fields[1], fields[2]
            else:
                rule_type, learn_text, use_text = "", "true", "true"
            rule_platform, rule_tail = _split_rule_id(rule_id, platform)
            parsed.append(
                (
                    rule_platform,
                    rule_tail,
                    rule_type.strip().lower(),
                    _flag(learn_text),
                    _flag(use_text),
                )
            )

        # 精确：平台与尾号都命中；平台留空则退为「任意平台的这个尾号」。
        any_platform: tuple[bool, bool] | None = None
        platform_default: tuple[bool, bool] | None = None
        for rule_platform, rule_tail, rule_type, learn, use in parsed:
            if rule_type and rule_type != chat_type:
                continue
            if rule_tail:
                if rule_tail != session_id.rsplit(":", 1)[-1]:
                    continue
                if rule_platform == platform:
                    return (learn, use)
                if not rule_platform and any_platform is None:
                    any_platform = (learn, use)
            elif rule_platform and rule_platform == platform and platform_default is None:
                platform_default = (learn, use)
        if any_platform is not None:
            return any_platform
        if platform_default is not None:
            return platform_default

        # 全局默认：平台与尾号都空，优先取类型一致的，否则取第一条（先命中）。
        fallback: tuple[bool, bool] | None = None
        for rule_platform, rule_tail, rule_type, learn, use in parsed:
            if rule_platform or rule_tail:
                continue
            if rule_type == chat_type:
                return (learn, use)
            if fallback is None:
                fallback = (learn, use)
        return fallback

    def learn_enabled(self, group: str, session_id: str) -> bool:
        """是否从这个会话收集 `group`（expression/jargon）的素材。"""
        item = self._item(group, session_id)
        return True if item is None else item[0]

    def use_enabled(self, group: str, session_id: str) -> bool:
        """是否把已学到的 `group` 内容注入这个会话。"""
        item = self._item(group, session_id)
        return True if item is None else item[1]

    # ========== 学习黑名单 ==========

    def blacklisted(self, session_id: str, user_id: str) -> bool:
        """该用户在不学习名单里时不收集其发言。

        与 MaiBot 一致，黑名单只挡学习，不挡使用：用户不希望自己的话被学走，
        但仍应看到机器人正常使用已有表达。口径也照上游 `LearningBlacklistUser`
        精确到「平台 + 用户 ID」，与具体会话无关（同一个人在任何群/私聊里都
        被同一份黑名单覆盖），因此用当前会话的平台而不是整串会话 ID 比对。
        """
        platform = _platform_of(session_id)
        for fields in _rows(self.config.get("features_learning_blacklist")):
            rule_platform = fields[0] if fields else ""
            user = fields[1] if len(fields) > 1 else ""
            if not user or not rule_platform:
                continue
            if user == user_id and rule_platform == platform:
                return True
        return False
