"""人格分层：人设复用 AstrBot，行为准则与说话风格由插件补足。

MaiBot 把人格拆成三段，各管一件事：

- `personality`    她是谁、什么性格；
- `behavior_style` 行动准则：什么时候参与、什么时候安静；
- `reply_style`    说话的风格习惯。

本插件里第一段直接复用 AstrBot 的人格（`persona_manager`），第二、三段由
设置页提供。三段的分工与上游一致：`behavior_style` 只进决策侧（Planner）
的 system prompt，`reply_style` 只在回复侧与本次篇幅要求合并成一段。这样
人格只需要在 AstrBot 里维护一份，插件不再要求用户把同一段人设写两遍。

`multiple_reply_style` 是备用风格池：每次回复按 `multiple_probability` 抽一
条临时替换 `reply_style`，只影响本次回复，不改变配置本身。
"""

import random


class PersonaStyles:
    """行为准则、说话风格与备用风格的读取。"""

    def __init__(self, config: dict):
        self.config = config

    def _text(self, key: str) -> str:
        return str(self.config.get(key, "") or "").strip()

    def behavior_style(self) -> str:
        return self._text("features_behavior_style")

    def reply_style(self) -> str:
        return self._text("features_reply_style")

    def multiple_styles(self) -> list[str]:
        raw = self.config.get("features_multiple_reply_style", [])
        if isinstance(raw, str):
            raw = raw.splitlines()
        return [str(item).strip() for item in raw or [] if str(item).strip()]

    def probability(self) -> float:
        try:
            value = float(self.config.get("features_multiple_probability", 0) or 0)
        except (TypeError, ValueError):
            return 0.0
        return min(1.0, max(0.0, value))

    def pick_style(self) -> str:
        """本次回复使用的说话风格。

        未命中概率或风格池为空时用主风格。命中时返回备用风格，主风格不再
        参与——两条风格同时出现会互相抵消，说出来的话反而没有特点。
        """
        styles = self.multiple_styles()
        probability = self.probability()
        if styles and probability > 0 and random.random() < probability:
            return random.choice(styles)
        return self.reply_style()
