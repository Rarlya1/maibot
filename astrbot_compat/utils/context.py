"""Generic prompt rendering and planner result keys.

提示词的来源与 MaiBot 保持一致，分两类：

- 可在设置页改写的，文本存在 `prompts/zh-CN/`，由 `get_prompt()` 读取，
  配置里的非空覆盖值优先；
- 上游同样写死在代码里的（本批消息标记、回复指引、视觉输出格式、情节摘要、
  人物画像、回复切分），不进 `prompts/`，由调用方模块内的常量提供，免得把它们
  伪装成可编辑项。
"""

import re

from .schema import PROMPT_FIELD_PREFIX, prompt_defaults

SHOULD_REPLY = "should_reply"
REASON = "reason"
REPLY_MESSAGE_ID = "reply_message_id"
REPLY_REFERENCE = "reply_reference"
REPLY_STYLE = "reply_style"
REPLY_PICS = "reply_pics"
"""`reply` 的 `attach_pic` 解析结果：图片引用列表。"""
REPLY_EMOJI = "reply_emoji"
"""`reply` 的 `attach_emoji` 解析结果：表情包文件路径。"""
REPLY_MENTIONS = "reply_mentions"
"""`reply` 的 `attach_at` 解析结果：`(user_id, 显示名)` 列表。

上游在 `resolve_reply_attachments()` 里解析成 `AtComponent`，插件只把身份带回
交接层，组件在装饰阶段才拼进消息链——正文由核心生成，插件拿到正文的时点只能
在那里。
"""
GATE_DETAIL = "gate_detail"
PLANNER_JUDGED = "planner_judged"
PLANNER_INTERRUPTED = "planner_interrupted"
MERGED_ENTRIES = "merged_entries"
"""思考循环中途并入本轮的 entry 列表。

工具执行期间到达的消息会并入当前思考（对齐上游 `_ingest_pending_messages()`），
它们已从会话的待处理缓存里取出，因此必须随决策一起交回落库，否则历史会漏掉
这几条消息，后续上下文在它们的位置上断档。
"""


def render_template(template: str, **values: str) -> str:
    """Replace {{key}} placeholders without interpreting braces in supplied text."""
    return re.sub(r"\{\{(\w+)\}\}", lambda match: str(values.get(match[1], match[0])), template)


# 生效中的提示词快照。模块导入时先填内置文本，`reload_settings()` 再叠用户覆盖；
# 这样任何早于首次重载的 `get_prompt()` 调用（例如单测、`__init__` 早期的构造）
# 都能拿到内置文本，而不是抛 KeyError。
_prompt_overrides: dict[str, str] = dict(prompt_defaults())


def apply_overrides(values: dict | None) -> None:
    """重建提示词快照：内置文本打底，再用非空的用户覆盖。

    只在 `reload_settings()` 里调用（插件启动、WebUI 保存配置）。合并后的结果
    直接放进 `_prompt_overrides`，`get_prompt()` 因此只查内存——推理链路上一轮
    要调几十次 `get_prompt()`，每次都去比对 `prompts/` 目录 mtime 是纯浪费。
    """
    _prompt_overrides.clear()
    _prompt_overrides.update(prompt_defaults())
    for path, text in (values or {}).items():
        if not path.startswith(PROMPT_FIELD_PREFIX) or not isinstance(text, str):
            continue
        key = path[len(PROMPT_FIELD_PREFIX) :]
        if key in _prompt_overrides and text.strip():
            _prompt_overrides[key] = text


def get_prompt(key: str) -> str:
    """返回当前生效的提示词文本。

    快照由 `apply_overrides()` 在重载时填好，这里不再读盘。
    """
    try:
        return _prompt_overrides[key]
    except KeyError:
        raise KeyError(f"提示词 {key} 在 prompts/zh-CN/ 下没有对应模板") from None
