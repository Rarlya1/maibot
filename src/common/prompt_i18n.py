"""按上游模板名读取 AstrBot 的提示词快照和用户覆盖。"""

from ...astrbot_compat.utils.context import get_prompt, render_template
from ...astrbot_compat.utils.schema import FORMAT_PROMPTS, PROMPT_SETTING_KEYS, PROMPT_VARIABLE_ALIASES


def load_prompt(name: str, **kwargs: str) -> str:
    key = PROMPT_SETTING_KEYS.get(name, name)
    template = get_prompt(key)
    if not kwargs:
        return template
    # 设置页支持双花括号变量，正文和用户配置中的 JSON 不参与格式化。
    if name in FORMAT_PROMPTS or name in {
        "planner_default_private", "planner_passive_private", "planner_turn_action", "planner_turn_passive",
    }:
        if aliases := PROMPT_VARIABLE_ALIASES.get(name):
            kwargs = {aliases.get(key, key): value for key, value in kwargs.items()}
        return render_template(template, **kwargs)
    return template.format(**kwargs)
