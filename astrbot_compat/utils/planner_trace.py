"""Planner 工具循环记录落盘。

完整保留每轮请求、响应与执行结果，并供插件 WebUI 按摘要/详情读取。写入在
请求发出前或每轮结束后原子提交。

记录按会话限量保留，写入后立刻裁掉多出来的旧文件——对齐上游
`PromptPreviewLogger._trim_overflow()`：超出 `maisaka_prompt_preview_limit`
就删最旧的，恰好留下阈值数量。文件名以毫秒时间戳开头，字典序即时间序，
因此不需要为每个文件取 `mtime`。
"""

from __future__ import annotations

from astrbot.api import logger
from pathlib import Path
from typing import List
import json
import os
import tempfile
import time

# 每个会话最多保留多少份记录，对齐上游 `log.maisaka_prompt_preview_limit` 默认值
DEFAULT_TRACE_LIMIT = 256


def _safe_session(session_id: str) -> str:
    """把会话 ID 变成可做文件名的形式。

    冒号等字符在部分文件系统上不可用，统一换成下划线。
    """
    return "".join(
        char if char.isalnum() or char in "-._" else "_" for char in session_id
    )


def _filename(timestamp: float, session_id: str) -> str:
    """按触发时间命名，便于按时间排序定位。

    时间戳精确到毫秒并补零，字符串顺序即时间顺序。
    """
    moment = time.strftime("%Y%m%d-%H%M%S", time.localtime(timestamp))
    millis = int((timestamp % 1) * 1000)
    return f"{moment}-{millis:03d}_{_safe_session(session_id)}.json"


def _json_default(obj):
    """把无法直接序列化的对象按其自身字段展开成纯 JSON 结构。

    正常路径下 `contexts` 里的 part 已经是纯 dict（`_entry_blocks()` 产出
    `{"type": "text", "text": ...}`），走不到这里；保留这个兜底是为了兼容
    以后重新引入 pydantic 部件的情况。用 `mode="json"` 展开能拿到完整字段，
    包括未显式赋值但带默认值的 `type`，落盘结构与历史消息里
    `_normalise_content()` 的产出一致。
    """
    dump = getattr(obj, "model_dump", None)
    if callable(dump):
        return dump(mode="json")
    return str(obj)


def build_trace_summary(record: dict) -> dict:
    """按轮提取动作，判断器生成的调用只在补全动作中计一次。"""
    actions: List[str] = []
    for step in record.get("rounds", []):
        judgment = step.get("action_judgment")
        if judgment:
            actions.append(f"补全：{judgment['action']}")
        else:
            actions.extend(call["name"] for call in step.get("tool_calls", []))
    if record.get("status") == "running":
        outcome = "进行中"
    elif record.get("reply"):
        outcome = "已生成回复指导"
    else:
        outcome = "无回复指导"
    return {"outcome": outcome, "actions": list(dict.fromkeys(actions))}


class PlannerTraceStore:
    """Planner 工具循环记录的落盘目录，一次调用一个文件，不覆盖历史文件。"""

    def __init__(self, data_dir: str | Path, limit: int = DEFAULT_TRACE_LIMIT):
        self.data_dir = Path(data_dir)
        # 与会话无关的全局上限，按「每个会话」生效（见 `_trim_overflow`）。
        self.limit = max(1, int(limit))

    def begin_trace(
        self,
        session_id: str,
        provider_id: str,
        system_prompt: str,
        tools: list[dict],
        contexts: list[dict],
    ) -> dict:
        moment = time.time()
        trace_id = _filename(moment, session_id).removesuffix(".json")
        record = {
            "trace_id": trace_id,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(moment)),
            "timestamp_unix": round(moment, 3),
            "session_id": session_id,
            "provider_id": provider_id,
            "status": "running",
            "system_prompt": system_prompt,
            "tools": list(tools),
            "initial_contexts": contexts,
            "rounds": [],
        }
        self.write_trace(record)
        return record

    def write_trace(self, record: dict) -> bool:
        """原子更新一份完整 planner 调用记录。"""
        path = self.data_dir / "planner_traces"
        temp_path: Path | None = None
        try:
            path.mkdir(parents=True, exist_ok=True)
            fd, temp_name = tempfile.mkstemp(prefix="planner-trace-", suffix=".tmp", dir=path)
            temp_path = Path(temp_name)
            with os.fdopen(fd, "w", encoding="utf-8") as file_obj:
                json.dump(record, file_obj, ensure_ascii=False, indent=2, default=_json_default)
                file_obj.flush()
                os.fsync(file_obj.fileno())
            os.replace(temp_path, path / f"{record['trace_id']}.json")
        except Exception as e:
            logger.warning(f"[MaiBot] Planner 记录落盘失败: {e}")
            return False
        finally:
            if temp_path is not None and temp_path.exists():
                temp_path.unlink()
        self._trim_overflow(record.get("session_id", ""))
        return True

    def _trim_overflow(self, session_id: str) -> None:
        """裁掉该会话超出上限的旧记录。

        对齐上游 `_trim_overflow()`：文件名以毫秒时间戳开头，字典序即时间序，
        因此直接按文件名排序、删除最旧的那批，不必逐个取 `mtime`。
        写盘失败时 `write_trace` 提前返回，不会走到这里。
        """
        path = self.data_dir / "planner_traces"
        # 文件名形如 `<时间戳>_<安全会话名>.json`，后缀即会话名
        suffix = f"_{_safe_session(session_id)}.json"
        try:
            with os.scandir(path) as entries:
                names = [
                    entry.name
                    for entry in entries
                    if entry.is_file() and entry.name.endswith(suffix)
                ]
        except OSError as e:
            logger.warning(f"[MaiBot] Planner 记录清扫失败: {e}")
            return
        overflow = len(names) - self.limit
        if overflow <= 0:
            return
        names.sort()
        for name in names[:overflow]:
            try:
                (path / name).unlink()
            except OSError as e:
                logger.warning(f"[MaiBot] 删除过期 Planner 记录失败: {name}, error={e}")

    def list_traces(
        self, session_id: str = "", limit: int = 100, *, sessions_only: bool = False
    ) -> list[dict]:
        """按时间倒序列出 planner 记录摘要或会话概览。

        摘要现算，旧记录无需回填；每项附带 `summary`（工具名、动作、结论），
        前端据此在已加载的记录上按动作筛选。会话概览按最近一条记录排序，
        统计每个会话保留的全部记录，不受记录列表的 limit 限制。
        """
        path = self.data_dir / "planner_traces"
        if not path.is_dir():
            return []
        items: list[dict] = []
        sessions = {}
        for file_path in sorted(path.glob("*.json"), reverse=True):
            try:
                record = json.loads(file_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            sid = record.get("session_id")
            if not sid or (session_id and sid != session_id):
                continue
            if sessions_only:
                if sid not in sessions:
                    sessions[sid] = {
                        "session_id": sid,
                        "timestamp": record["timestamp"],
                        "timestamp_unix": record.get("timestamp_unix"),
                        "count": 0,
                    }
                sessions[sid]["count"] += 1
                continue
            item = {
                key: record.get(key)
                for key in ("trace_id", "timestamp", "session_id", "provider_id", "status")
            }
            item["summary"] = build_trace_summary(record)
            items.append(item)
            if len(items) >= limit:
                break
        return list(sessions.values()) if sessions_only else items

    def read_trace(self, trace_id: str) -> dict | None:
        """读取单份 planner 完整记录。

        与列表一致：摘要现算，旧记录也带 `summary`，字段以 `rounds` 等原始
        内容为准，不依赖落盘时的派生字段。
        """
        if not trace_id or any(
            not (char.isalnum() or char in "._-") for char in trace_id
        ):
            return None
        try:
            record = json.loads(
                (self.data_dir / "planner_traces" / f"{trace_id}.json").read_text(encoding="utf-8")
            )
        except (OSError, json.JSONDecodeError):
            return None
        if isinstance(record, dict):
            record["summary"] = build_trace_summary(record)
        return record
