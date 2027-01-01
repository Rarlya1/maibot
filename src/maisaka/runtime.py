"""会话级运行时状态与主流程。

每个 `ChatRuntime` 对应一个 `unified_msg_origin`，持有该会话的批次、锁、待处理消息、
wait、中断和裁切状态；插件主体只保留宿主能力与运行时工厂。结构对应上游
`MaisakaHeartFlowChatting`，事件对象、Provider 和 conversation 持久化由 AstrBot 适配。

消息仍以 entry 字典承载，以便保留 AstrBot 消息链、图片准备状态和事件交接信息。
"""

from astrbot.api.event import AstrMessageEvent, MessageChain
from astrbot.api.message_components import Plain
from astrbot.core.utils.session_lock import session_lock_manager
from collections import deque
from contextvars import Context as TaskContext
from typing import Deque, Dict, List, Literal, Optional, Sequence, Set, Tuple
import asyncio
import json
import time
import uuid

from ...astrbot_compat.adapters.compaction import ResponseRequest
from ...astrbot_compat.core import prepare_entry
from ...astrbot_compat.core.history_compressor import maintain_history
from ...astrbot_compat.core.tooling import AgentWakeupEvent, PlainInput, TurnStatus
from ...astrbot_compat.utils import (
    MERGED_ENTRIES,
    REASON,
    REPLY_EMOJI,
    REPLY_MENTIONS,
    REPLY_MESSAGE_ID,
    REPLY_PICS,
    REPLY_STYLE,
    SHOULD_REPLY,
    load_history,
    record_send_result,
    save_entries,
)
from ...astrbot_compat.utils.persist import _anchor_of, _item_text
from ..chat.debounce import MessageDebouncer
from ..chat.debounce.message_adapter import get_message_shape
from ..chat.message_receive.message import MessageInfo, SessionMessage, UserInfo
from ..common.data_models.message_component_data_model import MessageSequence, TextComponent
from ..common.logger import get_logger
from ..config.config import global_config
from ..core.tooling import ToolSpec
from .quote.counter import ReplyQuoteContext, ReplyQuoteCounter
from .scenes.base import ChatScene
from .scenes.factory import create_turn_scheduler, get_session_scene
from .tool_discovery import search_tool_specs
from .turn_trigger.gates import RECENT_PRESENCE_WINDOW_SECONDS

logger = get_logger("maisaka_runtime")

MAX_INTERNAL_ROUNDS = 16


class PlannerInterruptController:
    """维护当前可打断的 Planner 请求；同一次请求只打断一次。"""

    def __init__(self) -> None:
        self._flag: Optional[asyncio.Event] = None
        self._requested = False

    def bind(self, interrupt_flag: asyncio.Event) -> None:
        """绑定当前可打断请求使用的中断标记。"""

        self._flag = interrupt_flag
        self._requested = False

    def unbind(self, interrupt_flag: asyncio.Event) -> None:
        """解绑当前可打断请求的中断标记。"""

        if self._flag is interrupt_flag:
            self._flag = None
        self._requested = False

    def request(self) -> Literal["request", "duplicate", "idle"]:
        """尝试发起打断，返回 request/duplicate/idle。"""

        if self._flag is None:
            return "idle"
        if self._requested:
            return "duplicate"

        self._requested = True
        self._flag.set()
        return "request"


async def wait_ready(entries: List[dict]) -> List[dict]:
    """等待 entries 准备完成，返回其中未被跳过的部分。"""
    if entries:
        await asyncio.gather(*(entry["_ready"].wait() for entry in entries))
    return [entry for entry in entries if not entry.get("_skip")]


def remove_entry(entries: List[dict], entry: dict) -> None:
    try:
        entries.remove(entry)
    except ValueError:
        pass


class DeferredToolRuntime:
    """按当前 Planner 轮次维护可用声明，发现记录只从本会话的可见历史恢复。"""

    def __init__(self, tool_specs: List[dict], deferred_specs: Optional[Dict[str, dict]]) -> None:
        # 执行表包括上下文中已加载的工具，末尾加载时不把它们追加到请求前缀。
        self.active_specs = {spec["name"]: spec for spec in tool_specs}
        if not tool_specs:
            self._current_action_tool_names: Set[str] = set()
        else:
            self._current_action_tool_names = {spec["name"] for spec in tool_specs}
        self._tool_search_tail_loading = global_config.experimental.tool_search_tail_loading
        self.discovered_tool_names: Set[str] = set()
        self.deferred_tool_specs_by_name: Dict[str, ToolSpec] = {}
        if deferred_specs:
            self.update_deferred_tool_specs(list(deferred_specs.values()))

    def set_current_action_tool_names(self, tool_names: Sequence[str]) -> None:
        """记录本轮行动阶段实际可见的工具名称，对齐上游 `set_current_action_tool_names()`。"""

        self._current_action_tool_names = {str(name or "").strip() for name in tool_names if str(name or "").strip()}

    def is_action_tool_currently_available(self, tool_name: str) -> bool:
        """判断工具当前是否处于行动阶段可用集合，对齐上游 `is_action_tool_currently_available()`。"""

        normalized_name = str(tool_name or "").strip()
        if not normalized_name:
            return False
        return normalized_name in self._current_action_tool_names or normalized_name in self.active_specs

    def update_deferred_tool_specs(self, deferred_tool_specs: Sequence[dict]) -> None:
        """刷新当前会话的 deferred tools 池，并清理失效的已发现工具。"""

        next_specs_by_name: Dict[str, ToolSpec] = {}
        for spec in deferred_tool_specs:
            tool_spec = ToolSpec(name=spec["name"], description=spec["description"], parameters_schema=spec["parameters"])
            normalized_name = tool_spec.name.strip()
            if not normalized_name:
                continue
            next_specs_by_name[normalized_name] = tool_spec

        self.deferred_tool_specs_by_name = next_specs_by_name
        self.discovered_tool_names.intersection_update(next_specs_by_name.keys())

    def sync_discovered_deferred_tools_with_context(
        self,
        selected_history: Sequence[dict],
    ) -> None:
        """根据当前实际上下文中的 tool_search 调用链同步已发现 deferred tools。

        已激活 deferred tool 必须能在本轮上下文中找到对应的 tool_search call 与 result。
        当这条调用链被上下文窗口裁掉后，工具会重新折回 deferred tools 提示中。
        """

        visible_tool_names = self._extract_visible_tool_search_discoveries(selected_history)
        self.discovered_tool_names = visible_tool_names.intersection(self.deferred_tool_specs_by_name.keys())

    def _extract_visible_tool_search_discoveries(
        self,
        selected_history: Sequence[dict],
    ) -> Set[str]:
        """提取当前上下文中仍有完整 tool_search call/result 支撑的工具名。"""

        # AstrBot 的回执只有调用 ID，同一 ID 在下一条 assistant 中可复用。
        tool_search_call_ids: Set[str] = set()
        discovered_tool_names: Set[str] = set()
        for message in selected_history:
            if message["role"] != "tool":
                tool_search_call_ids = {
                    call["id"] for call in message.get("tool_calls", [])
                    if message["role"] == "assistant" and call.get("function", {}).get("name") == "tool_search"
                    and call.get("id")
                }
                continue
            if message.get("tool_call_id") not in tool_search_call_ids:
                continue
            tool_search_call_ids.remove(message["tool_call_id"])
            if message.get("success") is False:
                continue
            discovered_tool_names.update(self._parse_tool_search_result_tool_names(_item_text(message)))
        return discovered_tool_names

    def _parse_tool_search_result_tool_names(self, content: str) -> Set[str]:
        """从 tool_search 的历史结果文本中解析有效 deferred tool 名称。"""

        discovered_tool_names: Set[str] = set()
        try:
            structured_content = json.loads(content)
        except (TypeError, ValueError):
            structured_content = None

        if isinstance(structured_content, dict):
            raw_tool_names = structured_content.get("matched_tool_names")
            if isinstance(raw_tool_names, list):
                for raw_tool_name in raw_tool_names:
                    normalized_name = str(raw_tool_name).strip()
                    if normalized_name in self.deferred_tool_specs_by_name:
                        discovered_tool_names.add(normalized_name)

        for raw_line in content.splitlines():
            normalized_line = raw_line.strip()
            if normalized_line.startswith("## ") and normalized_line.endswith(("（本次新发现）", "（此前已发现）")):
                normalized_line = "- " + normalized_line[3:]
            if not normalized_line.startswith("- "):
                continue
            normalized_name = normalized_line[2:].split("（", 1)[0].strip()
            if normalized_name in self.deferred_tool_specs_by_name:
                discovered_tool_names.add(normalized_name)

        return discovered_tool_names

    def get_discovered_deferred_tool_specs(self) -> List[ToolSpec]:
        """返回当前会话中已发现、且仍然有效的 deferred tools。"""

        return [
            tool_spec
            for tool_name, tool_spec in self.deferred_tool_specs_by_name.items()
            if tool_name in self.discovered_tool_names
        ]

    def build_deferred_tools_reminder(self) -> str:
        """构造供 planner 使用的 deferred tools 提示消息。"""

        # 末尾加载模式的目录不随激活改变；普通模式只列出尚未展开的工具。
        deferred_tool_specs = [
            spec for name, spec in self.deferred_tool_specs_by_name.items()
            if self._tool_search_tail_loading or name not in self.discovered_tool_names
        ]
        if not deferred_tool_specs:
            return ""

        tool_lines: List[str] = []
        for index, tool_spec in enumerate(deferred_tool_specs, start=1):
            tool_name = tool_spec.name.strip()
            tool_description = tool_spec.description.strip()
            if tool_description:
                tool_lines.append(f"{index}. {tool_name}: {tool_description}")
            else:
                tool_lines.append(f"{index}. {tool_name}")

        reminder_lines = [
            "<system-reminder>",
            "以下工具当前未直接暴露给你，但可以通过 tool_search 工具发现并在后续轮次中使用：",
            *tool_lines,
            "",
            "如需其中某个工具，请先调用 tool_search。tool_search 只负责发现工具，不直接执行。",
            "</system-reminder>",
        ]
        return "\n".join(reminder_lines)

    def search_deferred_tool_specs(
        self,
        query: str,
        *,
        limit: int,
    ) -> List[ToolSpec]:
        """按名称或简要描述搜索 deferred tools。"""

        return search_tool_specs(list(self.deferred_tool_specs_by_name.values()), query, limit=limit)

    def discover_deferred_tools(self, tool_names: Sequence[str]) -> List[str]:
        """将指定 deferred tools 标记为已发现，并返回本次新发现的工具名。"""

        newly_discovered_tool_names: List[str] = []
        for raw_tool_name in tool_names:
            normalized_name = str(raw_tool_name).strip()
            if not normalized_name or normalized_name not in self.deferred_tool_specs_by_name:
                continue
            if normalized_name in self.discovered_tool_names:
                continue
            self.discovered_tool_names.add(normalized_name)
            newly_discovered_tool_names.append(normalized_name)
        return newly_discovered_tool_names


class MaisakaHeartFlowChatting:
    """单个会话的运行时：接收、防抖、批次、加锁、决策与落库。

    对齐上游 `MaisakaHeartFlowChatting`：上游由 `heartflow_manager` 按
    `session_id` 创建并缓存实例，消息经 `register_message()` 进入；插件由
    插件本体按 `unified_msg_origin` 创建并缓存，入口仍是 `register_message()`。

    宿主能力（配置、provider、图片识别、记忆与学习）走 `host` 反向访问——
    与上游 runtime 直接读 `global_config`、持有 `_reasoning_engine` 的分工
    一致：会话状态在这个对象里，宿主适配留在插件。
    """

    _STATE_RUNNING: Literal["running"] = "running"
    _STATE_WAIT: Literal["wait"] = "wait"
    _STATE_STOP: Literal["stop"] = "stop"
    _pending_wait_after_reply: bool = False

    def __init__(self, host, session_id: str) -> None:
        self.host = host
        self.session_id = session_id
        self.log_prefix = f"[{session_id}]"
        self._quote_counter = ReplyQuoteCounter(session_id)
        self._recent_activity: Deque[Tuple[float, bool]] = deque()
        self._last_bot_at: Optional[float] = None
        self._fixed_message_debouncer = MessageDebouncer()
        self._message_debounce_was_enabled = False
        self._reply_finished = asyncio.Event()
        self._reply_finished.set()
        self.pending: List[dict] = []
        self.batch: dict | None = None
        self.sequence = 0
        self.followup_task: Optional[asyncio.Task] = None
        self.followup_request: Optional[dict] = None
        self._planner_interrupt = PlannerInterruptController()
        # 连续定时等待次数：对齐上游 `runtime._consecutive_wait_count`。每调用
        # 一次 `wait` 加一，任何其他工具执行或本轮不再以等待收尾即清零。它跨
        # 逻辑回合存活——清零点只看「做了什么」，不看回合是否结束，否则
        # 「本轮 wait 结束、下轮 wait」永远累计不起来。
        # 唤醒标记：planner 处于 wait 时靠它被新消息提前叫醒。与中断标记分开，
        # 中断是「丢弃本轮请求」，唤醒是「到点或来消息就继续」。
        self._wake = asyncio.Event()
        # 定时等待的起止信息:群聊 wait 期间收到消息按等待进度掷概率决定是否
        # 提前唤醒,对齐上游 `_resume_wait_on_message()` 的
        # `p = 0.16t² + 0.08t`。非等待态为 None。
        self._agent_state: Literal["running", "wait", "stop"] = self._STATE_STOP
        self._pending_wait_tool_call_id: Optional[str] = None
        self._pending_wait_logical_turn_id: Optional[str] = None
        self._pending_wait_started_at: Optional[float] = None
        self._pending_wait_seconds: Optional[float] = None
        self._consecutive_wait_count = 0
        self.tool_history: Dict[str, List[dict]] = {}
        self.history_lock = asyncio.Lock()
        self.planner_request_snapshot: Optional[ResponseRequest] = None
        # 冷启动只恢复半窗，提交共享滚动摘要后位点归零。
        self._trimmed_count: Optional[int] = None
        # 已裁前缀最后一条的 `消息id：` 锚点。只靠长度判位点不够：`/reset` 清空
        # 会话后重新长过旧长度时，旧位点会把新消息的前若干条静默跳过。锚点对不上
        # 就说明这已是另一段历史，位点作废。
        self._trimmed_anchor = ""
        self.message_timestamps: Dict[str, float] = {}
        self._bot_platform = ""
        self._bot_platform_nickname = ""
        self._bot_group_cardname = ""
        self._message_turn_scheduler = create_turn_scheduler(self)

    def set_trimmed_count(self, count: int, anchor: str = "") -> None:
        """更新已裁前缀长度与锚点。"""
        self._trimmed_count = count
        self._trimmed_anchor = anchor if count > 0 else ""

    def next_sequence(self) -> int:
        """为入口消息分配递增序号，保证处理顺序与到达顺序一致。"""
        if self.followup_task and not self.followup_task.done():
            self.followup_task.cancel()
            # 续判没有入站 leader 接手 pending，新消息必须自己开批。
            self.followup_task = None
            self._enter_stop_state()
        self.sequence += 1
        return self.sequence

    def join_batch(self, event, entry: dict) -> bool:
        """把 entry 加入批次，返回是否为批次 leader。"""
        is_leader = self.batch is None
        if is_leader:
            self.batch = {"entries": [], "leader_event": event}
        self.batch["entries"].append(entry)
        return is_leader

    def drop_batch(self) -> dict | None:
        batch = self.batch
        self.batch = None
        return batch

    def is_locked(self) -> bool:
        return self._agent_state != self._STATE_STOP or not self._reply_finished.is_set()

    def record_activity(self, *, is_bot: bool) -> None:
        """记录近期活跃度，不在运行时保留宿主的消息正文。"""
        now = time.time()
        if is_bot:
            self._last_bot_at = now
        self._recent_activity.append((now, is_bot))
        while self._recent_activity and self._recent_activity[0][0] < now - RECENT_PRESENCE_WINDOW_SECONDS:
            self._recent_activity.popleft()

    @property
    def scene(self) -> ChatScene:
        """会话类型唯一决定场景；场景无状态，运行状态都存在这个对象里。

        对齐上游 `MaisakaHeartFlowChatting.scene`：那边从 `chat_stream` 取
        `is_group_session`，插件从 `unified_msg_origin` 的第二段取，口径见
        `scenes.factory.is_group_session_id()`。
        """
        return get_session_scene(self.session_id)

    async def register_message(self, event) -> None:
        """登记一条新消息并推进批次。

        对齐上游 `register_message()` 的顺序：场景标记触发 → 防抖观察 → 场景
        收口 → 批次。与上游的差别在于 AstrBot 用事件而非消息对象，因此「是否
        跳过」的判断留在插件入口（`on_feature_message`）。
        """
        if global_config.expression.use_vector_expression and self.host._embedding_provider() is not None:
            service = self.host.expression_vector_service
            service.index.ensure_history_backfill_task(index_path=service.index_path)
        is_private = event.is_private_chat()
        window = self._fixed_message_debouncer
        entry = self.host._new_entry(event)
        message = entry["_session_message"]
        self._quote_counter.record(message)
        # 顺序照上游 `_register_message()`：先按场景规则标记提及与强制触发，
        # 再观察防抖。反过来的话「@ 或提及」这一档拿到的还是入口的初值。
        self.scene.update_message_trigger(self, message)
        self._observe_message_debounce(message, self.host._arrival_of(event) or time.time(), event)

        # 只有决策阶段可以向当前思考追加消息。已交给宿主的批次不能再改，
        # 后到消息由自己的 leader 在下一批收集，等待上轮发送结束。
        if self._agent_state != self._STATE_STOP:
            self.pending.append(entry)
            # 唤醒调度器重新检查批次，不在入站时逐条判断 wait。快速反应只打断在途请求。
            self._wake.set()
            self._request_planner_interrupt_for_message(message)
            await prepare_entry(self.host.context, self.host._run_settings, event, entry)
            if entry.get("_skip"):
                if entry in self.pending:
                    self.pending.remove(entry)
                    if not self.pending:
                        window.consume()
                return
            # 活跃度只统计真正能进上下文的条目：上游从 `_chat_history` 里按
            # `count_in_context` 统计，被跳过的消息从不入历史，因此这里也得
            # 等 `prepare_entry` 判定之后才记，否则会虚增近期消息数、压低概率。
            # 私聊不设动态门控，这些计数没人消费，不记。
            if not is_private:
                self.record_activity(is_bot=False)
            event.stop_event()
            return

        is_leader = self.join_batch(event, entry)
        try:
            await prepare_entry(self.host.context, self.host._run_settings, event, entry)
            if entry["_skip"]:
                self.handle_skipped_leader(window, entry, is_leader)
                return
            if not is_private:
                self.record_activity(is_bot=False)
            if not is_leader:
                event.stop_event()
                return

            await self._reply_finished.wait()
            await self._wait_for_message_quiet_period()
        except asyncio.CancelledError:
            self.handle_skipped_leader(window, entry, is_leader)
            raise

        batch = self.drop_batch()
        window.consume()
        # 先上锁再等待在途的消息准备完成：此后到达的消息都进缓存。
        self._enter_running_state()
        await self.settle(batch)

    def _request_planner_interrupt_for_message(self, message: SessionMessage) -> None:
        """快速反应模式下，用新消息打断运行中的 Planner。"""
        if self._agent_state != self._STATE_RUNNING or not self.scene.is_group:
            return
        if not global_config.chat.reply_timing.planner_message_steering or self.silent_reason():
            return

        request_result = self._planner_interrupt.request()
        if request_result == "idle":
            return
        if request_result == "duplicate":
            logger.info(
                f"{self.log_prefix} 收到新消息，但当前请求已发起过一次规划器打断，"
                f"本次不重复打断; 消息编号={message.message_id}"
            )
            return

        logger.info(
            f"{self.log_prefix} 收到新消息，发起规划器打断; "
            f"消息编号={message.message_id} 缓存条数={len(self.pending)} "
            f"时间戳={time.time():.3f}"
        )

    async def drain_cached(self, entries: Sequence[dict] = ()) -> List[dict]:
        """收齐决策期间的缓存，等在途消息准备完成后统一结束本批。"""
        if not self.pending:
            return []
        await self._wait_for_message_quiet_period()
        # 识图期间仍保留到期的窗口，新到消息可并入，但不再开一轮等待。
        collected: List[dict] = []
        known = {item["message_id"] for item in entries}
        while self.pending:
            pending, self.pending = self.pending, []
            for item in await wait_ready(pending):
                if item["message_id"] in known:
                    continue
                known.add(item["message_id"])
                collected.append(item)
        self._fixed_message_debouncer.consume()
        return collected

    def _get_message_quiet_period_remaining_seconds(self) -> float:
        """返回本批消息距离防抖截止还需等待的秒数；关闭防抖或批次已到期时为 0。"""
        if not self._is_message_debounce_enabled():
            return 0.0
        deadline = self._fixed_message_debouncer.deadline
        return 0.0 if deadline is None else max(0.0, deadline - time.monotonic())

    async def _wait_for_message_quiet_period(self) -> None:
        """等待消息批次允许判断；新消息会唤醒等待并重算，兼容截止时间提前和延后；停止时可取消。"""
        debouncer = self._fixed_message_debouncer
        while True:
            remaining = self._get_message_quiet_period_remaining_seconds()
            if remaining <= 0:
                break
            debouncer.changed.clear()
            try:
                # 定期重算，使关闭配置也能结束本轮等待，无需再来一条消息。
                await asyncio.wait_for(debouncer.changed.wait(), timeout=min(remaining, 0.5))
            except TimeoutError:
                pass

    def _observe_message_debounce(self, message: SessionMessage, received_at: float, event: AstrMessageEvent) -> None:
        """在触发调度之前更新截止时间；开关热重载时清除旧批次。"""
        mode = self._get_message_debounce_mode()
        enabled = self._is_message_debounce_enabled()
        if enabled != self._message_debounce_was_enabled:
            self._fixed_message_debouncer.consume()
            self._message_debounce_was_enabled = enabled
        if mode == "off":
            return
        if message.is_notify or message.is_bot:
            return
        kind, length = get_message_shape(event)
        timing = global_config.chat.reply_timing
        reason = self._fixed_message_debouncer.observe(
            author=message.message_info.user_info.user_id,
            is_bare_image=kind == 1 and length == 0,
            is_pure_emoji=kind == 2 and length == 0,
            mode=mode,
            at_bot=message.is_at or message.is_mentioned,
            received_at=received_at,
            wall_time=time.time(),
            now=time.monotonic(),
            batch_limit=timing.debounce_max_seconds,
            mention_limit=timing.debounce_mention_seconds,
        )
        reason = self.scene.finish_debounce(self, message, reason)
        deadline = self._fixed_message_debouncer.deadline
        if deadline is not None:
            mode_label = {"fast": "快速", "natural": "自然", "steady": "沉稳"}[mode]
            logger.debug(
                f"{self.log_prefix} 消息防抖：档位={mode_label}，规则={reason}，"
                f"剩余等待={max(0.0, deadline - time.monotonic()):.3f} 秒，"
                f"待处理={len(self.pending) + 1} 条，消息编号={message.message_id}"
            )

    def _enter_stop_state(self) -> None:
        """切换到停止状态。"""
        self._agent_state = self._STATE_STOP
        self._reset_consecutive_wait_count("stop_state")
        self._clear_wait_state()

    def _enter_running_state(self) -> None:
        """切换到运行状态，不清理 wait 工具挂起信息。"""

        self._agent_state = self._STATE_RUNNING

    def _clear_wait_state(self) -> None:
        """清理 wait 工具挂起状态。"""

        self._pending_wait_tool_call_id = None
        self._pending_wait_after_reply = False
        self._pending_wait_logical_turn_id = None
        self._pending_wait_started_at = None
        self._pending_wait_seconds = None

    def _reset_consecutive_wait_count(self, reason: str) -> None:
        """重置连续 wait 计数。"""

        if self._consecutive_wait_count <= 0:
            return
        logger.debug(f"{self.log_prefix} 连续 wait 计数已重置: 原计数={self._consecutive_wait_count} 原因={reason}")
        self._consecutive_wait_count = 0

    def _enter_counted_wait_state(
        self,
        seconds: Optional[float] = None,
        tool_call_id: Optional[str] = None,
        logical_turn_id: Optional[str] = None,
        after_reply: bool = False,
    ) -> int:
        """进入 wait 状态并返回连续次数；多次等待由下一轮上下文提醒，不强制停止。"""

        self._consecutive_wait_count += 1
        self._enter_wait_state(
            seconds=seconds,
            tool_call_id=tool_call_id,
            logical_turn_id=logical_turn_id,
            after_reply=after_reply,
        )
        return self._consecutive_wait_count

    def _enter_wait_state(
        self,
        seconds: Optional[float] = None,
        tool_call_id: Optional[str] = None,
        logical_turn_id: Optional[str] = None,
        after_reply: bool = False,
    ) -> None:
        """切换到等待状态。"""

        if not tool_call_id or not logical_turn_id:
            raise ValueError("进入 wait 状态必须绑定非空 tool_call_id 和 logical_turn_id")
        self._agent_state = self._STATE_WAIT
        self._pending_wait_tool_call_id = tool_call_id
        self._pending_wait_after_reply = after_reply
        self._pending_wait_logical_turn_id = logical_turn_id
        self._pending_wait_started_at = time.monotonic()
        self._pending_wait_seconds = seconds
        self._wake.clear()
        if not self._pending_wait_after_reply and self.pending:
            # 工具执行期间收到的消息也能唤醒刚进入的 wait，避免漏掉已有新输入。
            self._wake.set()

    def _consume_pending_wait_state(self) -> Tuple[str, str, float, Optional[float]]:
        """消费当前 wait 挂起状态，供 wait 完成消息回填。"""

        tool_call_id = self._pending_wait_tool_call_id
        logical_turn_id = self._pending_wait_logical_turn_id
        if not tool_call_id or not logical_turn_id:
            raise RuntimeError("不存在可补齐的 wait 工具调用")
        started_at = self._pending_wait_started_at
        requested_seconds = self._pending_wait_seconds
        elapsed_seconds = max(0.0, time.monotonic() - started_at) if started_at is not None else 0.0
        self._clear_wait_state()
        return tool_call_id, logical_turn_id, elapsed_seconds, requested_seconds

    async def wait_for_wake(self, seconds: int, *, tool_call_id: str, logical_turn_id: str) -> bool:
        """等待定时器或本会话消息，唤醒后由推理循环补齐原工具回执。"""
        is_followup = self.followup_task is asyncio.current_task()
        self._enter_counted_wait_state(seconds=seconds, tool_call_id=tool_call_id, logical_turn_id=logical_turn_id)
        try:
            async with asyncio.timeout(seconds):
                while True:
                    await self._wake.wait()
                    if self.scene.is_group:
                        await self._wait_for_message_quiet_period()
                    self._wake.clear()
                    if not self.pending:
                        continue
                    if self.silent_reason() or self._message_turn_scheduler._resume_wait_on_message():
                        return True
                    # 本批已参与唤醒判断。保留消息缓存，后续新消息重新开防抖窗口。
                    self._fixed_message_debouncer.consume()
        except TimeoutError:
            return False
        except asyncio.CancelledError:
            if self._pending_wait_logical_turn_id == logical_turn_id:
                self._clear_wait_state()
            raise
        finally:
            if not is_followup:
                self._enter_running_state()
            elif self.followup_task is asyncio.current_task():
                self._agent_state = self._STATE_STOP

    def handle_skipped_leader(
        self, window: MessageDebouncer, entry: dict, is_leader: bool
    ) -> None:
        """清理准备失败或取消的消息，避免批次残留阻塞会话。"""
        batch = self.batch
        if batch is not None:
            remove_entry(batch["entries"], entry)
        if not is_leader:
            return

        self.drop_batch()
        window.consume()
        orphans = list((batch or {}).get("entries") or [])
        if not orphans:
            return
        # 批次内已 stop_event 的消息回不到主流程，直接落库。
        self._enter_running_state()
        task = asyncio.create_task(self.drain_batch(orphans))
        self.host._followups.add(task)
        task.add_done_callback(self.host._followups.discard)

    async def settle(self, batch: dict) -> None:
        """在锁内完成决策，并决定放行回复还是写入历史。"""
        event = batch.get("leader_event")
        # 除交回主流程外，任何出口都要掐断事件，避免未经判定的默认回复。
        stop = True
        try:
            entries = sorted(
                await wait_ready(batch["entries"]), key=lambda i: i["sequence"]
            )
            while entries:
                if await self.dispatch(event, entries):
                    # AstrBot 每个入站事件独占一个 pipeline 任务。分段发送、附件与
                    # turn 提交都在它返回之前完成；取消或无输出也会结束该任务。
                    if event is not None:
                        self._reply_finished.clear()
                        asyncio.current_task().add_done_callback(
                            lambda _: self._reply_finished.set(), context=TaskContext()
                        )
                    stop = False
                    return
                entries = sorted(
                    await self.drain_cached(),
                    key=lambda i: i["sequence"],
                )
        except Exception as e:
            logger.error(f"[MaiBot] 规划异常: {e}")
        finally:
            if stop and event is not None:
                event.stop_event()
            await self.release()

    async def _save(self, entries: List[dict]) -> None:
        """写入一批消息。

        conversation 是整段覆盖写（读全文 → 追加 → 写回），与图片块回填的
        读改写必须互斥，否则后写的一次会把先写的那次整个盖掉。

        **工具往返不写进 conversation**：planner 的工具（`wait` / `reply` /
        `query_memory` …）只存在于插件的工具表里，宿主那一轮回复用的是 AstrBot
        自己的工具集。若把这些 `assistant(tool_calls: wait)` 留在 conversation，
        交棒后核心按历史照着调 `wait`，就会得到 `Tool not found` 并跳过该次调用
        （核心 `tool_loop_agent_runner.py` 的 `未找到指定的工具` 分支）。

        上游不存在这个问题：planner 的工具执行记录走 `store_tool_info()` 单独存，
        replyer 从消息表 `find_messages()` 读到的只有真实会话消息，两边不混。
        插件只在会话运行时保留 Planner 工具链，推理记录单独落盘。
        """
        cid = await save_entries(self.host.context.conversation_manager, self.session_id, entries)
        if cid:
            await self.maintain_history(entries, cid)

    async def maintain_history(self, entries: List[dict], cid: str) -> None:
        """静默、观望与宿主回复提交后共用会话级历史维护。"""
        try:
            async with self.history_lock:
                provider = None if self.silent_reason() else self.host.decider._resolve_provider(self.session_id)
                _, _, _, count, anchor = await maintain_history(
                    self.host.context.conversation_manager, self.session_id, self.scene.max_context_size, [],
                    trimmed_count=self._trimmed_count, trimmed_anchor=self._trimmed_anchor,
                    tool_history=self.tool_history, provider=provider, cid=cid, runtime=self,
                )
                self.set_trimmed_count(count, anchor)
            if any(item.get("unrecognized_images") for item in entries):
                task = asyncio.create_task(self.host._fill_image_blocks(self.session_id, entries, cid))
                self.host._image_tasks.add(task)
                task.add_done_callback(self.host._on_image_memory_task_done)
        except Exception:
            logger.exception(f"[MaiBot] 会话历史维护失败: {self.session_id}")

    async def drain_batch(self, entries: List[dict]) -> None:
        try:
            await self._reply_finished.wait()
            ready = await wait_ready(entries)
            if ready:
                await self._save(ready)
        except Exception as e:
            logger.warning(f"[MaiBot] 批次兜底保存失败: {e}")
        finally:
            await self.release()

    async def release(self) -> None:
        """释放锁，并把释放前一刻到达的消息写入历史。"""
        try:
            while self.pending:
                leftover = await self.drain_cached()
                if leftover:
                    await self._save(leftover)
        except Exception as e:
            logger.warning(f"[MaiBot] 释放前保存残留消息失败: {e}")
        finally:
            self._enter_stop_state()

    def _get_effective_reply_frequency(self) -> float:
        """返回当前会话生效的回复频率，对齐上游 `_get_effective_reply_frequency()`。"""
        return self.scene.effective_reply_frequency(self)

    @staticmethod
    def _format_reply_frequency_for_display(frequency: float) -> str:
        """将回复频率格式化为日志中易读的数值，对齐上游 `_format_reply_frequency_for_display()`。"""
        normalized_frequency = max(0.0, float(frequency))
        return f"{normalized_frequency:.3f}（{normalized_frequency * 100:.1f}%）"

    def _get_base_reply_frequency(self) -> float:
        """返回当前会话类型对应的基础回复频率，对齐上游 `_get_base_reply_frequency()`。"""
        return self.scene.base_reply_frequency(self.session_id)

    def _is_reply_frequency_silent(self) -> bool:
        """判断当前会话是否因群聊频率为 0 或私聊暂停而静默接收，对齐上游 `_is_reply_frequency_silent()`。"""
        return self._get_effective_reply_frequency() <= 0.0

    def _get_pending_message_count(self) -> int:
        """统计当前尚未进入内部循环的新消息数量，对齐上游 `_get_pending_message_count()`。"""
        return len(self.pending)

    def _has_pending_messages(self) -> bool:
        """判断当前是否存在待处理缓存消息，对齐上游 `_has_pending_messages()`。"""
        return bool(self.pending)

    def _get_message_debounce_mode(self) -> str:
        """返回当前会话的防抖档位，对齐上游 `_get_message_debounce_mode()`。"""
        return self.scene.debounce_mode

    def _is_message_debounce_enabled(self) -> bool:
        """判断当前会话是否开启消息防抖，对齐上游 `_is_message_debounce_enabled()`。"""
        return self._get_message_debounce_mode() != "off"

    def _has_pending_wait_tool_call(self) -> bool:
        """判断当前是否存在待补齐回执的 wait 工具调用，对齐上游 `_has_pending_wait_tool_call()`。"""
        return bool(self._pending_wait_tool_call_id)

    def _get_pending_wait_tool_call_ids(self) -> Set[str]:
        """返回当前挂起的 wait 工具调用编号集合，对齐上游 `_get_pending_wait_tool_call_ids()`。"""
        if not self._pending_wait_tool_call_id:
            return set()
        return {self._pending_wait_tool_call_id}

    def get_reply_quote_context(self, target: SessionMessage) -> Optional[ReplyQuoteContext]:
        """读取发送前快照；合法历史目标无序号时由规则直接引用，对齐上游 `get_reply_quote_context()`。"""
        return self._quote_counter.snapshot(target)

    def silent_reason(self) -> str:
        """静默消费时返回场景给出的说明，否则返回空串。

        对齐上游 `_is_reply_frequency_silent()`：生效频率为 0 即静默——群聊看
        生效的 `talk_value`（含时段规则），私聊只看暂停开关。判据本身在场景层，
        这里只决定本批要不要进 Planner。
        """
        if not self._is_reply_frequency_silent():
            return ""
        return self.scene.silent_reason

    async def dispatch(self, event, entries: List[dict]) -> bool:
        """对一批消息做一次决策，返回是否已交回主流程回复。"""
        session_id = self.session_id
        host = self.host
        if silent := self.silent_reason():
            # 静默消费：消息按到达顺序入库、维护历史，不进入 Planner。上游
            # `_handle_silent_turn()` 同样先落库再结束本轮，且不记空闲退避。
            logger.info(f"[MaiBot] {silent}，静默接收 {len(entries)} 条消息，不进入判断")
            await self._save(entries)
            return False
        decision = await host.decider.decide(event, session_id, entries)
        should_reply = bool(decision.get(SHOULD_REPLY))
        merged_entries = list(decision.get(MERGED_ENTRIES) or [])
        saved_entries = [*entries, *merged_entries]
        selected_id = decision.get(REPLY_MESSAGE_ID, "")
        selected = decision.get("history_target") or next(
            (item for item in saved_entries if item["message_id"] == selected_id),
            saved_entries[-1] if should_reply else saved_entries[0],
        )

        # 回复额度不能在这里记：决策通过不等于消息发得出去。核心在
        # `agent_sub_stages/internal.py::process` 会因为消息链没有可识别的输入
        # （例如纯 `@` 唤醒）直接 return，事件就此结束，而这一行已经记过一次。
        # 上游 `builtin_tool/reply.py` 也把 `record_planner_reply()` 放在发送成功
        # 之后，判定放行与记账分开。`host._mark_reply_sent()` 由发送后钩子调用。
        host.decider.log(session_id, saved_entries, decision, selected)

        if not should_reply:
            await self._save(saved_entries)
            return False

        if event is None:
            # 孤儿批次没有可放行的事件，只能按观望落库，但必须返回 True
            # 终止循环，否则下一轮仍然拿不到事件。
            await self._save(saved_entries)
            return True

        # 决策完成后才取出缓存，避免决策期间的消息进入本轮上下文；
        # 回复分支把它们并入上下文，观望分支由 `settle` 交给下一轮判定。
        cached = await self.drain_cached()
        self.prepare_reply(event, decision, selected, [*saved_entries, *cached], len(cached))
        return True

    def prepare_reply(self, event, decision: dict, selected: dict, batch: List[dict], cached_count: int) -> None:
        """新消息和发送后唤醒共用同一条宿主交接链。"""
        event.set_extra("planner_expression_intent", decision.get("expression_intent"))
        # 引用快照只绑定显式目标，抽签留到拿到最终正文后。
        quote_target_id = str(decision.get(REPLY_MESSAGE_ID) or "").strip()
        quote_context = None
        if quote_target_id:
            target = selected.get("_session_message")
            if target is None or target.message_id != quote_target_id:
                target = SessionMessage(session_id=self.session_id, message_id=quote_target_id)
            quote_context = self.get_reply_quote_context(target)
        self.host.handover.prepare(
            event,
            selected,
            batch,
            cached_count,
            str(decision.get(REASON, "") or ""),
            str(decision.get(REPLY_STYLE, "") or ""),
            quote_target_id,
            list(decision.get(REPLY_MENTIONS) or ()),
            list(decision.get(REPLY_PICS) or ()),
            str(decision.get(REPLY_EMOJI) or ""),
            decision.get("emoji_hash", ""),
            frequency=self.scene.quote_frequency,
            quote_context=quote_context,
        )

        state = self.host.handover.state_of(event)
        if supplement := decision.get("reply_supplement"):
            state["media"] = supplement.media
            state["trailing_mentions"] = supplement.trailing_mentions
        state["reply_tool_results"] = decision.get("reply_tool_results", [])
        state["logical_turn_id"] = decision.get("logical_turn_id")
        state["reply_call_id"] = decision.get("reply_call_id")
        state["sequence"] = self.sequence
        state["after_reply"] = decision.get("after_reply", "wait")
        state["wait_seconds"] = decision.get("wait_seconds")

    def record_sent_message(self, event: AstrMessageEvent, chain: MessageChain) -> SessionMessage:
        """按实际发送顺序计数；出站使用内部编号，不能复用触发事件的入站编号。"""
        texts = [TextComponent(part.text) for part in chain.chain if isinstance(part, Plain)]
        message = SessionMessage(
            message_id="sent:" + uuid.uuid4().hex, platform=self.session_id, session_id=self.session_id,
            message_info=MessageInfo(UserInfo(str(event.get_self_id() or "bot"), global_config.bot.nickname)),
            raw_message=MessageSequence(texts), processed_plain_text="".join(part.text for part in texts).strip(),
            received_at=time.time(), is_bot=True,
        )
        self._quote_counter.record(message)
        if self.scene.is_group:
            self.record_activity(is_bot=True)
        return message

    async def send_reply_item(self, event: AstrMessageEvent, message: MessageChain, delay: float) -> bool:
        """逐项发送回复，任一项失败后停止本批，不触发发送后续判。"""
        if event.get_extra("planner_send_failed"):
            return False
        if delay > 0:
            await asyncio.sleep(delay)
        results = event.get_extra().setdefault("planner_send_results", [])
        before = len(results)
        if event.get_extra("agent_stop_requested"):
            record_send_result(event, message, False)
            return False
        try:
            response = await event.send(message)
        except Exception:
            if len(results) == before:
                record_send_result(event, message, False)
            logger.exception(f"[MaiBot] 发送回复分段或附件失败，session_id={self.session_id}")
            return False
        if len(results) == before:
            record_send_result(event, message, response)
        if not results[-1]["success"]:
            return False
        # event.send() 不走 respond 主流程，补发的各段都要单独计入引用距离。
        self.record_sent_message(event, message)
        return True

    def schedule_followup(self, event, state: dict) -> None:
        """宿主成功结束并实际发送后，同一意向只调度一次。"""
        if not state.get("completed") or not state.get("sent") or state.get("scheduled"):
            return
        if (not state.get("cid") or state["sequence"] != self.sequence or event.get_extra("agent_stop_requested")
                or not event.platform_meta.support_proactive_message
                or (state["after_reply"] != "continue" and state["wait_seconds"] is None)):
            return
        wake = AgentWakeupEvent(
            context=self.host.context, session=event.session, platform_meta=event.platform_meta,
            prompt="[回复后续判]", source="plugin", source_id="maibot", source_event=event,
        )
        wake.message_obj.group_id = event.get_group_id()
        wake.set_extra("maibot_followup_logical_turn_id", state["logical_turn_id"])
        wake.set_extra("maibot_reply_call_id", state["reply_call_id"])
        state["scheduled"] = True
        self.followup_task = asyncio.create_task(self.continue_after_reply(
            wake, state["cid"], state["batch"][-1]["message_id"], state["sequence"],
            state["after_reply"], state["wait_seconds"],
        ), context=TaskContext())
        self.host._followups.add(self.followup_task)
        self.followup_task.add_done_callback(self.host._followups.discard)

    async def continue_after_reply(
        self, wake: AgentWakeupEvent, cid: str, anchor: str, sequence: int, after: str, seconds: Optional[int],
    ) -> None:
        """只在成功发送并提交后续判。独立的等待不占用宿主会话锁。"""
        context = self.host.context
        manager = context.conversation_manager
        session_id = self.session_id
        try:
            await self._reply_finished.wait()
            for _ in range(self.host.decider.max_internal_rounds - 1):
                if after != "continue" and seconds is None:
                    return
                if after == "wait":
                    # 宿主实际发送成功后才进入回复后的定时等待，未发送的意向不计数。
                    self._enter_counted_wait_state(
                        seconds=seconds,
                        tool_call_id=wake.get_extra("maibot_reply_call_id"),
                        logical_turn_id=wake.get_extra("maibot_followup_logical_turn_id"),
                        after_reply=True,
                    )
                    await asyncio.sleep(seconds)
                    _, logical_turn_id, elapsed, requested = self._consume_pending_wait_state()
                    self._agent_state = self._STATE_STOP
                    wake.set_extra("maibot_followup_logical_turn_id", logical_turn_id)
                if self.sequence != sequence or self.silent_reason() or self.is_locked() or self.batch:
                    return
                async with session_lock_manager.acquire_lock(session_id):
                    if await manager.get_curr_conversation_id(session_id) != cid:
                        return
                    history = await load_history(manager, session_id)
                    if not any(m.get("role") == "user" and _anchor_of(m) == anchor for m in history):
                        return
                    if not history or history[-1].get("role") != "assistant" or history[-1].get("tool_calls"):
                        return
                trigger = "[回复已发送] 请结合刚才的回复继续思考；无需继续时调用不带时间的 wait。"
                if after == "wait":
                    trigger = self.host.decider._build_wait_completed_message(
                        elapsed_seconds=elapsed, requested_seconds=requested, has_new_messages=False,
                    )
                wake.set_extra("maibot_followup_trigger", trigger)
                wake.set_extra("maibot_references", None)
                decision = await self.host.decider._run_planner_loop(wake, session_id, [])
                if not decision.get(SHOULD_REPLY) or self.sequence != sequence or self.silent_reason():
                    return
                if await manager.get_curr_conversation_id(session_id) != cid:
                    return
                token = uuid.uuid4().hex
                request = {
                    "token": token, "decision": decision, "trace_id": wake.get_extra("maibot_trace_id"),
                    "sequence": sequence, "cid": cid, "anchor": anchor, "sent": False,
                    "references": wake.get_extra("maibot_references"),
                }
                self.followup_request = request
                try:
                    run = await context.agent.run_turn(
                        umo=session_id, conversation_id=cid, source_event=wake,
                        input_message=[PlainInput(text="[内部续判] 根据已有聊天和本轮指导继续发言。")],
                        metadata={"maibot_followup": token},
                    )
                    try:
                        result = await run.result()
                    except asyncio.CancelledError:
                        await run.cancel()
                        raise
                    if result.status != TurnStatus.COMPLETED or not request["sent"]:
                        return
                finally:
                    self.followup_request = None
                after, seconds = decision["after_reply"], decision["wait_seconds"]
                wake.set_extra("maibot_reply_call_id", decision.get("reply_call_id"))
        except Exception:
            logger.exception(f"[MaiBot] 发送后续判失败: {session_id}")
        finally:
            if self.sequence == sequence:
                self._enter_stop_state()
            if self.followup_task is asyncio.current_task():
                self.followup_task = None


ChatRuntime = MaisakaHeartFlowChatting
