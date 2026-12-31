"""插件配置的读取、校验与保存。

决策、识图和学习模型由 AstrBot 原生设置管理，其余配置收在 `webui_config` 分组下，
由插件可视化视图的「设置」页读写。
`_conf_schema.json` 仍是唯一的字段定义来源，设置页据此渲染控件。

AstrBot 传入的 `config` 是 `AstrBotConfig` 实例（`dict` 子类），带 `save_config()`
钩子，因此保存走宿主配置对象，不自行写文件。
"""

from ..utils.schema import (
    PROMPT_FIELD_PREFIX,
    field_specs,
    prompt_defaults,
    root_field_specs,
)

GROUP = "webui_config"

_TEXT_TYPES = ("string", "text")


def _builtin_prompt(path: str) -> str | None:
    """提示词字段的内置文本；非提示词字段返回 None。"""
    if not path.startswith(PROMPT_FIELD_PREFIX):
        return None
    return prompt_defaults().get(path[len(PROMPT_FIELD_PREFIX) :])


def coerce(meta: dict, value):
    """按 schema 类型转换前端传来的值。"""
    kind = meta.get("type")
    if kind == "bool":
        return bool(value)
    if kind == "int":
        return int(value)
    if kind == "float":
        return float(value)
    if kind in _TEXT_TYPES:
        return str(value)
    return value


class PluginSettings:
    """`webui_config` 分组的读写门面。"""

    def __init__(self, config):
        self._config = config

    def get(self, key: str, default=None):
        """读取配置项。

        取值顺序：`webui_config` 分组 -> 旧版扁平键 -> schema 默认值 -> `default`。
        第三级是必要的：AstrBot 首次加载时分组可能尚未写入，此时扁平键也不存在，
        若直接返回 `default` 会丢掉 schema 里声明的默认值。
        """
        group = self._config.get(GROUP)
        if isinstance(group, dict) and key in group:
            return group[key]
        if key in self._config:
            return self._config[key]
        meta = field_specs().get(key)
        if meta is not None and "default" in meta:
            return meta["default"]
        return default

    def snapshot(self) -> list[dict]:
        """当前配置的字段列表，供设置页渲染。"""
        fields = []
        for path, meta in field_specs().items():
            field = {
                "path": path,
                "label": str(meta.get("description") or path),
                "hint": str(meta.get("hint") or ""),
                "type": str(meta.get("type") or "string"),
                "default": meta.get("default"),
                "value": self.get(path, meta.get("default")),
            }
            if isinstance(meta.get("options"), list):
                field["options"] = meta["options"]
                labels = meta.get("labels")
                field["labels"] = labels if isinstance(labels, list) else meta["options"]
            if isinstance(meta.get("slider"), dict):
                field["slider"] = meta["slider"]
            if meta.get("advanced"):
                # 对齐上游 `json_schema_extra["advanced"]`:设置页默认折起,
                # 由顶栏「高级设置」开关统一展开。
                field["advanced"] = True
            if meta.get("_special"):
                # `select_provider` / `select_persona`：设置页据此渲染下拉，
                # 候选列表由 `get_settings` 一并返回。
                field["special"] = str(meta["_special"])
            builtin = _builtin_prompt(path)
            if builtin is not None:
                # 提示词字段的内置文本以 `prompts/zh-CN/` 为准：schema 里的
                # 同名副本只给 AstrBot 原生配置页做占位，插件设置页的「恢复默认」
                # 与「是否已覆盖」都要按文件文本判断，否则改过模板后仍会重置回旧文本。
                field["default"] = builtin
                if not str(field["value"] or "").strip():
                    # 配置里没存过覆盖值（空串）时，文本框显示内置文本，
                    # 看到的就是模型收到的那份。
                    field["value"] = builtin
            fields.append(field)
        return fields

    def snapshot_values(self) -> dict:
        """全部字段的当前值，键为点分路径。

        供需要跨前缀取值的模块使用（例如 `SessionPolicy` 同时读
        `features_*` 与 `max_context_size`）。`snapshot()` 是给设置页渲染用
        的列表，形状不同，不要互相替代。

        这里同时覆盖 schema 顶层字段：`src/config/config.py` 的 `reload()`
        只接受这一份快照，漏掉顶层的 `planner_provider_id` /
        `vision_provider_id` / `learn_provider_id` 会让三个模型选择恒为空。
        """
        return {
            path: self.get(path, meta.get("default"))
            for path, meta in {**root_field_specs(), **field_specs()}.items()
        }

    def apply(self, updates: dict) -> dict:
        """保存一批「点分路径 -> 值」更新。

        只接受 schema 里声明过的路径，避免设置页写入任意键。类型按 schema
        转换后再写入，非法值抛异常由调用方捕获。
        """
        specs = field_specs()
        unknown = sorted(set(updates) - set(specs))
        if unknown:
            raise ValueError(f"不支持的配置项: {', '.join(unknown)}")

        group = self._config.setdefault(GROUP, {})
        for path, value in updates.items():
            group[path] = coerce(specs[path], value)

        self._config.save_config()
        return {path: self.get(path) for path in updates}
