"""A_memorix 使用的插件实例与上游提示词。"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ...src.common.prompt_i18n import load_prompt as load_prompt

if TYPE_CHECKING:
    from ...main import MaiBot


plugin: MaiBot | None = None


def get_plugin() -> MaiBot:
    if plugin is None:
        raise RuntimeError("A_memorix 尚未绑定宿主")
    return plugin
