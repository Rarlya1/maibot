"""注意力漂移提示的词条、渲染形状与场景取值。"""

from unittest import TestCase
from unittest.mock import patch

from maibot.src.config.config import global_config
from maibot.src.config.official_configs import AttentionDriftConfig
from maibot.src.maisaka.attention_drift import (
    ANCHOR_POLICY_RULES,
    DRIFT_LEVEL_RULES,
    REACTION_STYLE_RULES,
    build_attention_drift_prompt_block,
    render_attention_drift_prompt,
)

EXPECTED_KEYS = {
    "drift": ("subtle", "active", "scattered", "wild"),
    "anchor": ("strict", "balanced", "loose"),
    "reaction": ("reserved", "natural", "lively"),
}

# 上游 `render_attention_drift_prompt()` 的 zh-CN 原文，档位 scattered / 回钩 balanced / 短反应 lively。
EXPECTED_SCATTERED_BALANCED_LIVELY = (
    "注意力漂移风格：\n"
    "- 你可以短暂被聊天里新鲜、好笑、反差强或熟悉的人和梗吸引，但每次漂移都必须能从最近消息里找到明确触发点。\n"
    "- 漂移不是单纯换话题，而是先抓一个突出的触发点，再用很短的拐弯制造“脑子突然亮了一下”的感觉。\n"
    "- 表现活跃联想，不要真的降效；不要为了显得分心而故意拖延、忽略任务或打散工具调用。\n"
    "- 不要医学化描述这种风格，不要自称 ADHD，也不要主动声明自己分心。\n"
    "- 漂移档位：明显发散。你可以明显地被支线、关键词、熟人语气或反差点勾走，先接住那个点再回到正题；回复里允许出现一次可理解的突然拐弯。\n"
    "- 回钩策略：自然回钩。可以短暂沿着支线说一句，但通常要让结尾或主要意思回到当前聊天。\n"
    "- 短反应风格：活泼短反应。更容易先用短促反应开头，但不要把回复拆得太碎，也不要每次都这样。\n"
)


class AttentionDriftRenderTest(TestCase):
    def test_rule_tables_keep_every_locale(self) -> None:
        for table, expected in (
            (DRIFT_LEVEL_RULES, EXPECTED_KEYS["drift"]),
            (ANCHOR_POLICY_RULES, EXPECTED_KEYS["anchor"]),
            (REACTION_STYLE_RULES, EXPECTED_KEYS["reaction"]),
        ):
            self.assertEqual(tuple(table), expected)
            for texts in table.values():
                self.assertEqual(set(texts), {"zh-CN", "en-US", "ja-JP"})

    def test_render_matches_upstream_chinese_template(self) -> None:
        config = AttentionDriftConfig(
            enabled=True, drift_level="scattered", anchor_policy="balanced", reaction_style="lively"
        )
        self.assertEqual(render_attention_drift_prompt(config), EXPECTED_SCATTERED_BALANCED_LIVELY)

    def test_render_picks_configured_rules(self) -> None:
        config = AttentionDriftConfig(
            enabled=True, drift_level="wild", anchor_policy="strict", reaction_style="reserved"
        )
        rendered = render_attention_drift_prompt(config)
        self.assertIn(DRIFT_LEVEL_RULES["wild"]["zh-CN"], rendered)
        self.assertIn(ANCHOR_POLICY_RULES["strict"]["zh-CN"], rendered)
        self.assertIn(REACTION_STYLE_RULES["reserved"]["zh-CN"], rendered)
        self.assertTrue(rendered.endswith(f"- {REACTION_STYLE_RULES['reserved']['zh-CN']}\n"))

    def test_disabled_config_renders_nothing(self) -> None:
        self.assertEqual(render_attention_drift_prompt(AttentionDriftConfig(enabled=False)), "")


class AttentionDriftSceneTest(TestCase):
    def test_unknown_chat_type_is_not_injected(self) -> None:
        self.assertEqual(build_attention_drift_prompt_block(None), "")

    def test_block_follows_scene_config(self) -> None:
        group = AttentionDriftConfig(enabled=True, drift_level="subtle", anchor_policy="loose", reaction_style="natural")
        private = AttentionDriftConfig(enabled=True, drift_level="wild", anchor_policy="strict", reaction_style="reserved")
        self.enterContext(patch.object(global_config.experimental, "group_attention_drift", group))
        self.enterContext(patch.object(global_config.experimental, "private_attention_drift", private))
        self.assertEqual(build_attention_drift_prompt_block(True), render_attention_drift_prompt(group))
        self.assertEqual(build_attention_drift_prompt_block(False), render_attention_drift_prompt(private))

    def test_disabled_scene_skips_injection(self) -> None:
        off = AttentionDriftConfig(enabled=False)
        self.enterContext(patch.object(global_config.experimental, "group_attention_drift", off))
        self.enterContext(patch.object(global_config.experimental, "private_attention_drift", off))
        self.assertEqual(build_attention_drift_prompt_block(True), "")
        self.assertEqual(build_attention_drift_prompt_block(False), "")
