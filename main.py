"""MaiBot 群聊回复决策插件。

消息进入 → 防抖合并 → 锁定会话并缓存后续消息
  → planner 模型输出决策
    → 不回复：消息按到达顺序写入 conversation
    → 回复：选中消息作为 prompt，其余作为上下文，继续 AstrBot 主流程

事件按 AstrBot 的优先级注册。会话调度和续判由 src/maisaka/runtime.py 管理。
"""

from astrbot.api import logger
from astrbot.api.event import AstrMessageEvent, ResultContentType, filter
from astrbot.api.message_components import Plain
from astrbot.api.provider import LLMResponse
from astrbot.api.star import Star, register
import asyncio
import functools

from .astrbot_compat.core import is_skipped_message
from .astrbot_compat.core.plugin_host import PluginHost
from .astrbot_compat.event.receive import ReceiveEvents
from .astrbot_compat.event.reply import ReplyEvents
from .astrbot_compat.utils import OneBotReplySender
from .astrbot_compat.utils.persist import _anchor_of
from .src.chat.image_system import periodic_image_cache_cleanup
from .src.chat.message_receive.bot import ChatBot
from .src.chat.replyer.gemini_output import GeminiReplyFormatError, normalize_gemini_reply
from .src.config.config import global_config
from .src.emoji_system.emoji_cache_cleanup import periodic_emoji_cache_cleanup


def _track_inflight(handler):
    """登记事件处理器为在途任务,供 `terminate()` 取消后等待。

    核心按消息触发处理器,不受插件跟踪。重载时旧实例的处理器可能仍在跑,
    若直接关闭 sqlite 连接就会抛 "Cannot operate on a closed database"。
    原函数签名不变,仍可直接挂 `filter.*` 装饰器。
    """

    @functools.wraps(handler)
    async def wrapper(self, *args, **kwargs):
        task = asyncio.current_task()
        if task is not None:
            self._inflight_handlers.add(task)
        try:
            return await handler(self, *args, **kwargs)
        finally:
            if task is not None:
                self._inflight_handlers.discard(task)

    return wrapper


@register("maibot", "Rarlya", "MaiBot回复决策", "1.0.0")
class MaiBot(PluginHost, ChatBot, ReceiveEvents, ReplyEvents, Star):
    terminate = PluginHost.terminate

    @filter.event_message_type(filter.EventMessageType.ALL, priority=99999)
    @_track_inflight
    async def on_feature_message(self, event: AstrMessageEvent):
        await self.message_process(event)

    @filter.event_message_type(filter.EventMessageType.ALL, priority=500)
    @_track_inflight
    async def on_group_message(self, event: AstrMessageEvent):
        session_id = event.unified_msg_origin
        # 机器人自身的消息与屏蔽词命中都在 `on_feature_message`（priority=99999
        # 先执行）里判过并 `stop_event()`，走不到这里。空消息与命令消息那道
        # 只 return 不停事件，所以下面还得自己挡一次。

        # 空消息与命令消息不进入批次。上游 `_observe_message_debounce()` 用
        # `message.is_command` 挡掉、`_handle_message()` 也不把它们放进
        # `message_cache`；AstrBot 里命令由别的 handler 与主流程处理，所以这里
        # 只本插件退出，不 `stop_event()`——否则 `/help` 之类的指令会失去响应。
        #
        # 不在这里挡会有两处后果：命令消息进防抖窗口，按「换人」重算别人的
        # 截止时刻；它若成为批次 leader，准备阶段判定跳过时
        # `handle_skipped_leader()` 会丢弃整批，同批已经 `stop_event()` 的真实
        # 消息被直接落库，一次判定都拿不到。
        #
        # 判据直接交给 `is_skipped_message()`，不再为表情包和语音单独开例外：
        # `component_text()` 已按上游产出 `[表情包]`、`[语音消息]` 占位，两者
        # 拼出的正文都非空，`is_skipped_message()` 对它们本来就返回 False。
        # （此前的例外建立在「`Face` 没有 `text`、拼出来是空串」这个旧缺陷上；
        # 占位补齐后例外成了恒真的死条件，留着会掩盖真正的空消息判定。）
        if event.get_extra("maibot_receive_aborted") is True or await is_skipped_message(event):
            return

        # 入口到此交给会话运行时：静默消费、防抖、批次、加锁、决策与落库都在
        # `ChatRuntime.register_message()` 里，与上游 `register_message()`
        # 的位置一致。静默判定也落在那条链上——上游在调度阶段判「频率为 0」，
        # 静默消息同样先经防抖成批，再由 `_handle_silent_turn()` 只消费、不入
        # Planner。
        await self.runtime_of(session_id).register_message(event)

    @filter.on_llm_request(priority=60)
    async def on_feature_llm_request(self, event: AstrMessageEvent, req):
        """向回复上下文注入人格分层、会话要求、关键词反应、记忆与学习成果。

        不要用 `if not req.system_prompt: return` 做「只处理回复请求」的过滤：
        `ProviderRequest.system_prompt` 默认是空串，宿主没配人格（persona 为空）
        时它一直为空，这条判断会把**整块注入全部挡掉**——表现是插件里的会话要求、
        关键词反应、记忆、画像一条都没进模型。`OnLLMRequestEvent` 只在
        `main_agent/builder.py` 与 `third_party.py` 两处触发，都是回复请求，
        本来就不需要额外的类型过滤。
        """
        session_id = event.unified_msg_origin
        metadata = event.get_extra("agent_metadata") or {}
        if token := metadata.get("maibot_followup"):
            runtime = self.runtime_of(session_id)
            request = runtime.followup_request
            if (not request or request["token"] != token or request["sequence"] != runtime.sequence
                    or not req.conversation or req.conversation.cid != request["cid"]
                    or not any(m.get("role") == "user" and _anchor_of(m) == request["anchor"] for m in req.contexts)
                    or await self.context.conversation_manager.get_curr_conversation_id(session_id) != request["cid"]):
                event.stop_event()
                return
            decision = request["decision"]
            target = decision.get("history_target") or {
                "message_id": "", "sender_id": event.get_sender_id(), "sender": event.get_sender_name(),
                "text": "", "components": [],
            }
            runtime.prepare_reply(event, decision, target, [], 0)
            event.set_extra("maibot_trace_id", request["trace_id"])
            event.set_extra("maibot_references", request["references"])
        state = self.handover.state_of(event)
        if state and req.conversation:
            state["cid"] = req.conversation.cid
        await self._inject_reply_context(event, req, state)

    @filter.on_llm_request(priority=40)
    async def on_expression_llm_request(self, event: AstrMessageEvent, req):
        """在历史和批次消息之后、本次用户消息之前，依次插入临时记忆参考与表达方式。

        上游 `_build_messages()` 把 `_build_expression_habits_block()` 的成果作为
        独立的 `RoleType.User` 上下文插入：system → 历史 → 表达 → 临时风格 →
        对话分析 → 本次用户消息。放进 system prompt 会变成身份设定的一部分，
        「可以视情况自由使用」这层弱约束在落笔时基本不起作用。

        优先级排在交接注入（50）之后：那里会把批次里其余消息 append 进
        `req.contexts`，之后追加才落在最后一条。抽签本身在
        `on_feature_llm_request`（60）完成，这里只取结果，保证同一轮回复多次
        请求看到的是同一批表达。
        """
        references = list(event.get_extra("maibot_reply_references", ()))
        if expressions := event.get_extra("planner_expressions"):
            # 措辞与上游 `_build_expression_habits_block()` 逐字一致：这是「可以
            # 视情况自由使用」的句式参考，不是必须照说的模板。
            lines = [f'- 当"{item["situation"]}"时，可以用"{item["style"]}"来表达。' for item in expressions]
            references.append("你可以视情况自由使用以下句式：\n" + "\n".join(lines))
        if references:
            req.contexts = [
                *(req.contexts or []),
                *({"role": "user", "content": text.strip(), "_no_save": True} for text in references if text.strip()),
            ]

    @filter.on_llm_response(priority=90)
    async def on_llm_response(self, event: AstrMessageEvent, resp: LLMResponse) -> None:
        """在宿主保存历史、分段和发送之前处理 MaiBot 的完整回复。"""
        if not global_config.debug.gemini_reply_compatibility or not event.get_extra("planner_should_reply"):
            return
        if resp.role != "assistant" or resp.is_chunk or resp.tools_call_name:
            return
        chain = resp.result_chain
        response_text = (
            "".join(item.text for item in chain.chain if isinstance(item, Plain)) if chain else resp.completion_text
        )
        if not response_text:
            return
        try:
            compatible_response = normalize_gemini_reply(response_text)
        except GeminiReplyFormatError as exc:
            resp.result_chain = None
            resp.completion_text = ""
            logger.warning(f"Gemini 回复兼容处理: session={event.unified_msg_origin} {exc}")
            return
        if compatible_response == response_text:
            return
        if not chain:
            resp.completion_text = compatible_response
            return

        # 正文是原文的连续子串。只裁切对应的文本组件，不移动图片等非文本内容。
        start = response_text.rindex(compatible_response)
        end = start + len(compatible_response)
        offset = 0
        kept = []
        for item in chain.chain:
            if not isinstance(item, Plain):
                kept.append(item)
                continue
            next_offset = offset + len(item.text)
            if start < next_offset and end > offset:
                item.text = item.text[max(0, start - offset):end - offset]
                kept.append(item)
            offset = next_offset
        chain.chain = kept

    @filter.on_decorating_result(priority=90)
    async def on_feature_decorating_result(self, event: AstrMessageEvent):
        """按宿主回复结果隔离分段、附件与回执。"""
        result = event.get_result()
        # 宿主跳过空回复、去重或发送失败时不会触发发送后钩子。
        # 同一事件产生下一条结果时，不得沿用上一条未发送的分段和附件。
        previous = event.get_extra("planner_reply_result")
        if previous is not None and previous is not result:
            for key in (
                "planner_reply_media", "planner_split_rest", "planner_split_tail",
                "planner_typo_corrections", "planner_typo_texts", "planner_send_failed", "planner_send_results",
                "planner_head_message",
            ):
                event.get_extra().pop(key, None)
        event.set_extra("planner_reply_result", result)
        if sender := event.get_extra("planner_onebot_sender"):
            sender.detach()

        # 内置 Agent 在收尾后把失败提示也包装成 LLM_RESULT，第三方 Runner 则有独立的错误类型。
        state = self.handover.state_of(event)
        if state and result is not None and (
            result.result_content_type == ResultContentType.AGENT_RUNNER_ERROR
            or (result.is_llm_result() and state.get("agent_failed"))
        ):
            result.chain.clear()
            event.stop_event()
            if trace_id := event.get_extra("maibot_trace_id"):
                await asyncio.to_thread(
                    self._record_host_stage, trace_id, event.unified_msg_origin, "AstrBot 回复失败",
                    {"text": "模型调用失败，未发送正文和附件。"},
                )

    @filter.on_decorating_result(priority=80)
    async def on_split_reply(self, event: AstrMessageEvent):
        """处理回复正文，拆出的部分在首条发出后按间隔补发。

        不依赖核心的「分段回复」：那个开关是全局的，且只按 Plain 组件切分，
        与本插件的长度/句数/条数上限不是一套规则。这里只保留首条在消息链
        里，让引用、@ 与回复前缀照常挂在首条，其余部分留到发送后补发。

        流式输出没有完整文本可拆，直接跳过。
        """
        result = event.get_result()
        if result is None or not result.chain:
            return
        if not global_config.response_post_process.enable_response_post_process:
            return
        # 外部插件可切换的分段开关，等价于上游 Hook 的 enable_splitter；
        # `planner_skip_post_process` 时连分段一起跳过。
        if event.get_extra("planner_skip_post_process") or event.get_extra(
            "planner_disable_splitter"
        ):
            return
        if result.result_content_type != ResultContentType.LLM_RESULT:
            return
        await self._split_reply(event, result)

    @filter.on_decorating_result(priority=75)
    async def on_typo_decorating_result(self, event: AstrMessageEvent):
        """逐段注入错别字，并记下纠正词属于哪一段。

        上游 `chinese_typo` 挂在 `maisaka.reply.after_split` 上，规则模式逐段抽签，
        词库模式整次回复抽一次，纠正段紧跟其所属的那一段。插件排在分段钩子（80）
        之后，因此拿到的是最终要发出去的各段正文，纠正消息才能引用**含错字的
        那条发言**而不是用户那条入站消息。见 `upstream-differences.md` P24。
        """
        result = event.get_result()
        if result is None or not result.chain:
            return
        if not global_config.response_post_process.enable_response_post_process:
            return
        if event.get_extra("planner_skip_post_process"):
            return
        if not global_config.typo.enabled or event.get_extra(
            "planner_disable_chinese_typo"
        ):
            return
        if result.result_content_type != ResultContentType.LLM_RESULT:
            return
        await self._inject_chinese_typos(event, result)

    @filter.after_message_sent(priority=10)
    @_track_inflight
    async def on_split_reply_sent(self, event: AstrMessageEvent):
        """首段由宿主发送；每段紧跟纠正词，随后按编排逐张发图。"""
        await self._send_remaining_segments(event, event.get_result())

    @filter.on_agent_begin()
    async def on_agent_begin(self, event: AstrMessageEvent, run_context):
        """续判的内部触发词不是新的用户发言。"""
        state = self.handover.state_of(event)
        if state and not state["batch"] and run_context.messages[-1].role == "user":
            run_context.messages[-1]._no_save = True

    @filter.on_agent_done()
    async def on_agent_done(self, event: AstrMessageEvent, run_context, response):
        """发送钩子与 Agent 收尾顺序不固定；任一失败都不能继续思考。"""
        state = self.handover.state_of(event)
        if not state:
            return
        state["agent_failed"] = run_context.run_end_reason == "error"
        if state["batch"] and run_context.run_end_reason == "completed" and response is not None:
            state["completed"] = True
            self.runtime_of(event.unified_msg_origin).schedule_followup(event, state)

    @filter.after_message_sent(priority=0)
    @_track_inflight
    async def on_after_message_sent(self, event: AstrMessageEvent):
        if sender := event.get_extra("planner_onebot_sender"):
            sender.detach()
        await self._record_sent_message(event)

    @filter.on_decorating_result(priority=70)
    async def on_decorating_result(self, event: AstrMessageEvent):
        state = self.handover.state_of(event)
        if not state:
            return
        # 优先级排在分段（80）与错别字（75）之后：上游是
        # 「后处理 → 分段 → 用首段正文抽签」（`reply.py` 先
        # `post_process_reply_message_items_async` 再取 `first_text`），正文长度
        # 直接决定群聊走 0.2093 还是 0.0861 那一支。此前在 100 抽签，量到的是
        # 未拆分、未加错别字的整段正文，长回复会被抽成短回复的概率。放到这些
        # 钩子之后，链上只剩首段（且已带错字），长度口径与上游一致。
        result = event.get_result()
        text = "".join(
            getattr(component, "text", "") or ""
            for component in (result.chain if result is not None else [])
        )
        self.handover.apply_quote(event, state, text)
        # @ 前缀在引用之后拼：`apply_quote` 会把 `Reply` 插到链首，这里再按
        # 「Reply 之后」的位置插入 @，两者顺序与上游「@ 前缀 + 首段正文」的
        # 相对位置一致，同时不破坏 AstrBot 按链首 `Reply` 定位引用对象的前提。
        self.handover.apply_mentions(event, state)
        # 图片作为独立发送项排在正文之后，不继承首段的引用与 @。
        self.handover.apply_attachments(event, state)
        if result is not None and result.is_llm_result() and event.get_platform_name() == "aiocqhttp":
            from astrbot.core.platform.sources.aiocqhttp.aiocqhttp_message_event import AiocqhttpMessageEvent

            if isinstance(event, AiocqhttpMessageEvent) and not event.get_extra("planner_onebot_sender"):
                sender = OneBotReplySender(event, self._record_host_stage)
                event.set_extra("planner_onebot_sender", sender)
                event.send_message = sender

    @filter.on_llm_request(priority=50)
    async def on_llm_request(self, event: AstrMessageEvent, req):
        state = self.handover.state_of(event)
        if not state or state.get("injected") or state.get("guide") is None:
            return
        try:
            await self.handover.inject(event, req, state)
            if trace_id := event.get_extra("maibot_trace_id"):
                await asyncio.to_thread(
                    self._record_host_stage, trace_id, event.unified_msg_origin, "AstrBot 请求",
                    {"messages": len(req.contexts or []), "expressions": len(event.get_extra("planner_expressions") or []),
                     "tool_result_chars": state.get("tool_result_chars", 0)},
                )
        except Exception as e:
            # 注入未完成时保留状态，避免后续流程拿不到缓存消息。
            logger.warning(f"[MaiBot] 注入决策理由失败: {e}")

    @filter.on_astrbot_loaded()
    async def on_astrbot_loaded(self):
        """宿主导入完成后再重算依赖 Provider 的配置，并起后台循环。

        `__init__` 里的那次 `reload_settings()` 早于 Provider 加载，`image_memory_enabled`、
        视觉 provider、表情替换决策模型都会算成「不可用」——表现是启动瞬间一批
        表情候选被逐个判失败、日志刷屏。这里重算一次，让派生状态与真实配置一致。
        """
        self.reload_settings()
        await self.chat_manager.initialize()
        await self.memory_flow.start()
        await self.image_writeback.start()
        if self._emoji_maintenance_task is not None:
            return
        self._emoji_maintenance_task = asyncio.create_task(self.emoji_manager.periodic_emoji_maintenance())
        self._emoji_cleanup_task = asyncio.create_task(periodic_emoji_cache_cleanup(self.emoji_manager))
        self._image_cleanup_task = asyncio.create_task(periodic_image_cache_cleanup())
