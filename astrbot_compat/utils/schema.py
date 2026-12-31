"""`_conf_schema.json` 的读取与展开，以及提示词纯文本的加载。

设置页渲染与配置门面取值以 schema 为唯一来源；提示词的内置文本则读
`prompts/zh-CN/{main,instructions}/*.prompt`，与上游 MaiBot 一致：能在 WebUI 改的提示词是纯文本文件，
其余写死在代码里，不进 schema。放在 `utils` 而不是 `core`：`utils/context.py`
需要提示词文本，而 `utils` 不能反向依赖 `core`。
"""

from astrbot.api import logger
from pathlib import Path
from string import Formatter
import json

GROUP = "webui_config"
PACKAGE_ROOT = Path(__file__).resolve().parents[2]
SCHEMA_PATH = PACKAGE_ROOT / "_conf_schema.json"
PROMPTS_DIR = PACKAGE_ROOT / "prompts" / "zh-CN"
# 上游模板名对应的 AstrBot 设置键，用户已有覆盖值仍按原键读取。
PROMPT_SETTING_KEYS = {
    "emoji_content_filtration": "emoji_review_prompt",
    "emoji_grouped_tags": "emoji_tags_prompt",
    "emoji_replace": "emoji_replace_prompt",
    "jargon_compare_inference": "infer_jargon_compare",
    "jargon_inference_content_only": "infer_jargon_content_only",
    "jargon_inference_with_context": "infer_jargon",
    "maisaka_chat": "planner_default_group",
    "maisaka_chat_passive": "planner_passive_group",
    "maisaka_wait_reminder": "wait_reminder",
    "planner_memory_group": "query_memory_rule_group",
    "planner_memory_private": "query_memory_rule_private",
    "planner_turn_action": "turn_action",
    "planner_turn_passive": "turn_passive",
}
PROMPT_VARIABLE_ALIASES = {
    "jargon_inference_with_context": {"bot_name": "nickname", "raw_content_list": "evidence"},
}
# 这些上游模板用 str.format；设置页与已有覆盖值使用 {{key}}，示例 JSON 使用单层花括号。
FORMAT_PROMPTS = {
    "emoji_replace", "expression_evaluation", "jargon_compare_inference", "jargon_inference_content_only",
    "jargon_inference_with_context", "learn_jargon", "learn_style", "maisaka_chat", "maisaka_chat_lightweight",
    "maisaka_chat_passive",
}
# 提示词字段名前缀，与 `prompt_defaults()` 的键拼成完整配置路径
PROMPT_FIELD_PREFIX = "prompt_"

# schema 的读盘缓存，见 `load_schema()`
_schema_cache: dict = {}
# 展平结果缓存，见 `field_specs()` / `root_field_specs()`
_flat_cache: dict = {}


def _schema_mtime() -> float:
    """schema 文件的 mtime；读不到时返回 -1 让缓存必然失效。"""
    try:
        return SCHEMA_PATH.stat().st_mtime
    except OSError:
        return -1.0


# 提示词文本的读盘缓存，见 `prompt_defaults()`
_prompt_cache: dict = {}


def load_schema() -> dict:
    """读取插件 schema，按 mtime 缓存。

    设置页每次打开都会读一遍，重复读盘没有意义；按 mtime 失效是为了改完
    `_conf_schema.json` 不必重启进程。
    """
    try:
        mtime = _schema_mtime()
        cached = _schema_cache.get("value")
        if cached is not None and _schema_cache.get("mtime") == mtime:
            return cached
        schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8-sig"))
        _schema_cache.update(value=schema, mtime=mtime)
        return schema
    except Exception as e:
        logger.error(f"[MaiBot] 读取配置 schema 失败: {e}")
        return {}


def _flatten(items: dict, prefix: str = "") -> dict:
    """展开嵌套 object，返回「点分路径 -> 字段定义」。"""
    flat: dict = {}
    for key, meta in items.items():
        if not isinstance(meta, dict):
            continue
        path = f"{prefix}.{key}" if prefix else key
        if meta.get("type") == "object" and isinstance(meta.get("items"), dict):
            flat.update(_flatten(meta["items"], path))
            continue
        flat[path] = meta
    return flat


def field_specs() -> dict:
    """设置页字段定义，键为点分路径。

    展平结果按 schema 的 mtime 缓存：`PluginSettings.get()` 每轮推理会被调用
    上百次，每次重新 `_flatten()` 一份 183 项的字典没有意义。缓存口径与
    `load_schema()` 一致，改完 `_conf_schema.json` 自动失效。
    """
    mtime = _schema_mtime()
    if _flat_cache.get("field_mtime") != mtime:
        group = load_schema().get(GROUP) or {}
        _flat_cache["field"] = _flatten(group.get("items") or {})
        _flat_cache["field_mtime"] = mtime
    return _flat_cache["field"]


def root_field_specs() -> dict:
    """schema 顶层字段定义，键为点分路径。

    模型选择三项（`planner_provider_id` / `vision_provider_id` /
    `learn_provider_id`）留在顶层由 AstrBot 原生配置页渲染，不在
    `webui_config` 分组里，因此 `field_specs()` 不含它们；但
    `src/config/config.py` 要从这三项取值，缺了就会恒为空串。
    """
    mtime = _schema_mtime()
    if _flat_cache.get("root_mtime") != mtime:
        _flat_cache["root"] = _flatten(
            {key: meta for key, meta in load_schema().items() if key != GROUP}
        )
        _flat_cache["root_mtime"] = mtime
    return _flat_cache["root"]


def prompt_defaults() -> dict:
    """提示词的内置文本，键为去掉 `prompt_` 前缀的短名。

    主模板与指令按文件名映射到设置项，设置页和推理进程使用相同的默认文本。
    """
    paths = sorted(PROMPTS_DIR.glob("*/*.prompt"))
    mtime = tuple((path, path.stat().st_mtime_ns) for path in paths)
    if _prompt_cache.get("mtime") == mtime:
        return _prompt_cache["value"]

    texts = {}
    for path in paths:
        key = PROMPT_SETTING_KEYS.get(path.stem, path.stem)
        if key in texts:
            raise ValueError(f"提示词配置键重复：{key}（{path}）")
        text = path.read_text(encoding="utf-8")
        if path.stem in FORMAT_PROMPTS:
            aliases = PROMPT_VARIABLE_ALIASES.get(path.stem, {})
            text = "".join(
                literal + ("{{" + aliases.get(name, name) + "}}" if name else "")
                for literal, name, _, _ in Formatter().parse(text)
            )
        texts[key] = text
    _prompt_cache.update(value=texts, mtime=mtime)
    return texts
