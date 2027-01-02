from astrbot.api.event import ResultContentType
from astrbot.api.message_components import At, Forward, Image, Node, Nodes, Plain, Reply
from astrbot.api.star import StarTools
from astrbot.core.agent.events import RuntimeErrorInfo, TurnFinished, TurnResult, TurnStatus
from astrbot.core.agent.message import Message, dump_messages, load_messages
from astrbot.core.agent.tool import FunctionTool, ToolSet
from astrbot.core.agent_output import present_turn
from astrbot.core.db.conversation import persistent_messages
from astrbot.core.message.message_event_result import MessageEventResult
from astrbot.core.pipeline.respond.stage import RespondStage
from astrbot.core.platform.agent_wakeup_event import AgentWakeupEvent
from astrbot.core.platform.astrbot_message import Group
from astrbot.core.platform.message_session import MessageSession
from astrbot.core.platform.message_type import MessageType
from astrbot.core.platform.platform_metadata import PlatformMetadata
from astrbot.core.platform.sources.aiocqhttp.aiocqhttp_message_event import AiocqhttpMessageEvent
from astrbot.core.provider.entities import LLMResponse, ProviderRequest, TokenUsage
from astrbot.core.utils.session_lock import session_lock_manager
from dataclasses import replace
from datetime import datetime, timedelta
from mcp.types import CallToolResult, TextContent
from pathlib import Path
from PIL import Image as PILImage
from sqlalchemy.orm import sessionmaker
from sqlmodel import Session, create_engine, select
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, MagicMock, patch
import asyncio
import hashlib
import json
import numpy as np
import time

from maibot.astrbot_compat.adapters.compaction import ResponseRequest
from maibot.astrbot_compat.core.entries import prepare_entry
from maibot.astrbot_compat.core.errors import EmptyModelOutputError
from maibot.astrbot_compat.core.planner_tools import PlannerTurn, build_specs
from maibot.astrbot_compat.core.tooling import build_tool_exchange, build_tool_set, planner_output_items
from maibot.astrbot_compat.utils.forward import expand_forward_components
from maibot.astrbot_compat.utils import PlannerTraceStore, REASON, REPLY_EMOJI, REPLY_MENTIONS, REPLY_PICS, SHOULD_REPLY
from maibot.main import MaiBot
from maibot.src.chat.image_system import image_cache_cleanup
from maibot.astrbot_compat.event.image_processor import process_image_message
from maibot.src.chat.message_receive.message import MessageInfo, SessionMessage, UserInfo
from maibot.src.chat.message_receive.image_receive_compressor import ReceivedImage, process_received_images_in_message
from maibot.src.common.data_models.message_component_data_model import AtComponent, MessageSequence
from maibot.src.common.database import database
from maibot.src.common.database.database_model import DB_REGISTRY, Images, ImageType
from maibot.src.common.prompt_i18n import load_prompt
from maibot.src.common.utils import image_path
from maibot.src.common.utils.utils_image import ImageUtils
from maibot.src.config.config import global_config
from maibot.src.emoji_system import emoji_cache_cleanup
from maibot.src.llm_models.exceptions import InterruptedStreamOutput, ReqAbortException
from maibot.src.llm_models.payload_content.context_item import ProviderReplayFragment, ProviderScope, get_response_tool_calls
from maibot.src.maisaka.builtin_tool.reply import get_tool_spec as reply_spec
from maibot.src.maisaka.reply_supplement import (
    ReplySupplementPlan, SupplementResources, generate_reply_supplement, resolve_supplement,
)
from maibot.src.maisaka.tool_arguments import filter_tool_call_items
from maibot.src.maisaka.tool_discovery import TOOL_LOADED_INSTRUCTION
from maibot.src.maisaka.tool_result_store import tool_result_store
from maibot.src.services.memory_service import MemoryHit, MemorySearchResult


CHAT = "Mock:GroupMessage:A"


class FollowupTest(IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        root = self.enterContext(TemporaryDirectory())
        self.enterContext(patch.object(StarTools, "get_data_dir", return_value=root))
        context = MagicMock()
        context.get_config.return_value = {}
        context.get_all_embedding_providers.return_value = []
        self.plugin = MaiBot(context, {"webui_config": {"memory_enabled": False}})
        self.addAsyncCleanup(self.plugin.terminate)
        self.runtime = self.plugin.runtime_of(CHAT)
        self.runtime.silent_reason = MagicMock(return_value="")
        self.manager = context.conversation_manager
        self.manager.get_curr_conversation_id = AsyncMock(return_value="cid")
        self.history = [{"role": "user", "content": [{"type": "text", "text": "消息id：1"}]},
                        {"role": "assistant", "content": "先说这个"}]
        self.manager.get_conversation = AsyncMock(return_value=SimpleNamespace(revision=None, history=self.history))
        self.event = AgentWakeupEvent(context=context, session=MessageSession.from_str(CHAT),
                                      platform_meta=PlatformMetadata("Mock", "", "Mock"), prompt="问题", source="plugin")
        self.engine = self.plugin.decider

    async def test_stream_uses_final_response_once_and_binds_usage_and_tool_items(self) -> None:
        final = LLMResponse(
            "assistant", "先等等", reasoning_content="模型推理", id="provider-turn",
            tools_call_name=["wait"], tools_call_ids=["w"], tools_call_args=[{"seconds": 0, "extra": 1}],
            usage=TokenUsage(input_other=8, input_cached=12, output=3),
        )

        async def stream(**kwargs):
            yield LLMResponse("assistant", "先", is_chunk=True)
            yield LLMResponse("assistant", "等等", is_chunk=True)
            yield final

        specs = build_specs(False, False)
        turn = PlannerTurn(plugin=self.plugin, session_id=CHAT, user_id="甲", tool_specs=specs, passive_replyer=False)
        collected = []
        response, judgment = await self.engine.chat_loop_service.chat_loop_step(
            SimpleNamespace(text_chat_stream=stream), "系统", "问题", [], build_tool_set(specs), "required",
            turn=turn, collected=collected,
        )
        self.assertIsNone(judgment)
        self.assertEqual(collected, ["先等等"])
        self.assertEqual((response.content, response.reasoning), ("先等等", "模型推理"))
        self.assertEqual(response.tool_calls[0].args, {"seconds": 0})
        self.assertEqual({item.meta.logical_turn_id for item in response.output_items}, {turn.logical_turn_id})
        self.assertEqual(len(response.raw_messages), len(response.output_items))
        self.assertEqual((response.prompt_tokens, response.completion_tokens, response.total_tokens), (20, 3, 23))
        self.assertEqual((response.prompt_cache_hit_tokens, response.prompt_cache_miss_tokens), (12, 8))
        self.assertEqual(response.built_message_count, 2)
        self.assertEqual(response.tool_count, len(specs))

    async def test_incomplete_stream_and_provider_error_do_not_become_actions(self) -> None:
        async def stream(**kwargs):
            yield LLMResponse("assistant", "半段话", is_chunk=True)

        turn = PlannerTurn(plugin=self.plugin, session_id=CHAT, user_id="甲", tool_specs=[], passive_replyer=True)
        provider = SimpleNamespace(text_chat_stream=stream, text_chat=AsyncMock(return_value=LLMResponse("err", "请求失败")))
        args = (provider, "系统", "问题", [], ToolSet(), "auto")
        with self.assertRaises(EmptyModelOutputError):
            await self.engine.chat_loop_service.chat_loop_step(*args, turn=turn, collected=[])
        with self.assertRaisesRegex(RuntimeError, "请求失败"):
            await self.engine.chat_loop_service.chat_loop_step(*args, turn=turn)
        self.assertIsNone(self.runtime.planner_request_snapshot)

    async def test_day_boundary_and_bot_identity_stay_in_selected_chat(self) -> None:
        service = self.engine.chat_loop_service
        self.enterContext(patch.object(service, "_resolve_persona_prompt", return_value=""))
        self.history[0]["content"].insert(0, {"type": "text", "text": "昨天的问题"})
        self.runtime.message_timestamps.update({"1": datetime(2025, 5, 9, 23, 59, 11).timestamp(), "old": 1})
        self.event.message_obj.message_id = "2"
        self.event.message_obj.timestamp = datetime(2025, 5, 10, 0, 1, 2).timestamp()
        self.event.message_obj.self_id = "42"
        self.event.message_obj.message = [At(qq="42", name="群里的小麦"), Plain("早上好")]
        entry = self.plugin._new_entry(self.event)
        entry["text"] = "早上好"
        turn = PlannerTurn(plugin=self.plugin, session_id=CHAT, user_id="甲", tool_specs=[], passive_replyer=False)
        system, contexts = await service._build_request_messages(self.event, CHAT, [entry], None, turn)
        self.assertIn("群里的小麦", system)
        self.assertEqual(self.runtime._bot_platform_nickname, "群里的小麦")
        self.assertEqual(self.plugin.runtime_of("Mock:GroupMessage:B")._bot_platform_nickname, "")
        self.assertEqual(set(self.runtime.message_timestamps), {"1", "2"})
        self.assertIn('time="23:59:11"', str(contexts[0]))
        self.assertEqual(contexts[-2], {"role": "user", "content": "时间：2025-05-10 00:01:02"})
        self.assertIn("早上好", str(contexts[-1]))
        self.assertNotIn("时间：", str(turn.chat_history))

    async def test_interrupt_only_affects_current_streaming_request(self) -> None:
        started = asyncio.Event()
        cancelled = asyncio.Event()

        async def stream(**kwargs):
            yield LLMResponse("assistant", "前半", is_chunk=True)
            yield LLMResponse("assistant", "段", is_chunk=True)
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.set()

        provider = SimpleNamespace(text_chat_stream=stream)
        turn = PlannerTurn(plugin=self.plugin, session_id=CHAT, user_id="甲", tool_specs=[], passive_replyer=False)
        args = (provider, "系统", "问题", [], ToolSet(), turn, "required")
        controller = self.runtime._planner_interrupt
        self.assertEqual(controller.request(), "idle")
        task = asyncio.create_task(self.engine._run_interruptible_planner(*args))
        await asyncio.wait_for(started.wait(), 2)
        self.assertEqual(self.plugin.runtime_of("Mock:GroupMessage:B")._planner_interrupt.request(), "idle")
        self.assertEqual(controller.request(), "request")
        self.assertEqual(controller.request(), "duplicate")
        with self.assertRaises(ReqAbortException) as error:
            await asyncio.wait_for(task, 2)
        self.assertEqual(error.exception.partial_output.content, "前半段")
        self.assertEqual(error.exception.partial_output.tool_calls, [])
        self.assertTrue(cancelled.is_set())
        self.assertEqual(controller.request(), "idle")
        self.runtime.pending.append({"message_id": "新消息"})
        with self.assertRaises(ReqAbortException):
            await self.engine._run_interruptible_planner(*args)
        self.runtime.pending.clear()
        self.assertEqual(controller.request(), "idle")

    async def test_interrupt_cancels_pending_action_judgment(self) -> None:
        started = asyncio.Event()
        cancelled = asyncio.Event()

        async def stream(**kwargs):
            yield LLMResponse("assistant", "准备接话", is_chunk=True)
            yield LLMResponse("assistant", "准备接话")

        async def judge(**kwargs):
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.set()

        provider = SimpleNamespace(text_chat_stream=stream, text_chat=judge)
        turn = PlannerTurn(plugin=self.plugin, session_id=CHAT, user_id="甲", tool_specs=build_specs(False, False),
                           passive_replyer=False)
        task = asyncio.create_task(self.engine._run_interruptible_planner(
            provider, "系统", "问题", [], build_tool_set(list(turn.runtime.active_specs.values())), turn, "required",
        ))
        await asyncio.wait_for(started.wait(), 2)
        self.assertEqual(self.runtime._planner_interrupt.request(), "request")
        with self.assertRaises(ReqAbortException) as error:
            await asyncio.wait_for(task, 2)
        self.assertTrue(cancelled.is_set())
        self.assertEqual(error.exception.partial_output.content, "准备接话")
        self.assertEqual(self.runtime._planner_interrupt.request(), "idle")

    async def test_action_judge_reuses_planner_history_and_executes_one_reply(self) -> None:
        module = "maibot.src.maisaka.reasoning_engine."
        self.enterContext(patch(module + "get_instance_root", return_value=self.plugin.data_dir))
        self.enterContext(patch(module + "supports_modality", return_value=False))
        self.enterContext(patch.object(global_config.experimental, "passive_replyer", False))
        self.enterContext(patch.object(self.engine, "steering", False))
        self.enterContext(patch.object(self.engine, "_host_tools", return_value={}))
        self.enterContext(patch.object(self.engine.chat_loop_service, "_resolve_persona_prompt", return_value=""))
        self.enterContext(patch.object(self.engine, "_build_planner_injected_user_messages", return_value=["内部记忆"]))
        self.history[:] = [{"role": "user", "content": [{"type": "text", "text": text} for text in (
            "先说这个", "<system_reminder>User ID: 12, Nickname: 小明</system_reminder>", "消息id：1",
        )]}, {"role": "assistant", "content": "已确认"}, {"role": "user", "content": "通知", "is_notify": True}]

        async def chat(**kwargs):
            if "func_tool" in kwargs:
                self.history.append({"role": "user", "content": "迟到的新消息"})
                return LLMResponse("assistant", "告诉他明天见")
            return LLMResponse("assistant", '{"action":"reply","chat_anlyze":"不采纳"}')

        provider = SimpleNamespace(get_model=MagicMock(return_value="planner"), text_chat=AsyncMock(side_effect=chat))
        self.enterContext(patch.object(self.engine, "_resolve_provider", return_value=provider))
        entry = {"message_id": "2", "text": "什么时候见？", "sender": "小明"}
        decision = await self.engine._run_planner_loop(self.event, CHAT, [entry])
        self.assertTrue(decision[SHOULD_REPLY], decision[REASON])
        self.assertEqual(decision["reply_reference"], "告诉他明天见")
        self.assertEqual(provider.text_chat.await_count, 2)
        recent = json.loads(provider.text_chat.await_args.kwargs["prompt"])["recent_chat"]
        self.assertEqual([msg["text"].split("\n")[-1] for msg in recent], ["先说这个", "已确认", "什么时候见？"])
        self.assertIn('user="小明"', recent[0]["text"])
        self.assertIn('is_self_message="true"', recent[1]["text"])
        trace = PlannerTraceStore(self.plugin.data_dir).read_trace(self.event.get_extra("maibot_trace_id"))
        self.assertEqual(trace["rounds"][0]["action_judgment"]["model_name"], "planner")
        self.assertTrue(trace["rounds"][0]["tool_calls"][0]["call_id"].startswith("call_action_judge_"))

    async def test_cancelled_planner_closes_stream_and_unbinds_interrupt(self) -> None:
        started = asyncio.Event()
        closed = asyncio.Event()

        async def stream(**kwargs):
            try:
                started.set()
                await asyncio.Event().wait()
                yield LLMResponse("assistant", "已过期")
            finally:
                closed.set()

        turn = PlannerTurn(plugin=self.plugin, session_id=CHAT, user_id="甲", tool_specs=[], passive_replyer=False)
        task = asyncio.create_task(self.engine._run_interruptible_planner(
            SimpleNamespace(text_chat_stream=stream), "系统", "问题", [], ToolSet(), turn, "required",
        ))
        await asyncio.wait_for(started.wait(), 2)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertTrue(closed.is_set())
        self.assertEqual(self.runtime._planner_interrupt.request(), "idle")

    def test_native_exchange_serializes_text_and_only_executed_calls(self) -> None:
        response = LLMResponse("assistant", "已确认", tools_call_name=["wait", "reply"],
                               tools_call_args=[{"seconds": 0}, {}], tools_call_ids=["w", "r"])
        calls = get_response_tool_calls(planner_output_items(response))
        assistant, tool = build_tool_exchange(response, [
            (call.func_name, call.materialize_args(), call.call_id) for call in calls
        ], [{"content": "等待结束"}])
        self.assertEqual(assistant["content"], [{"type": "text", "text": "已确认"}])
        self.assertEqual(assistant["tool_calls"], [{"type": "function", "id": "w", "function": {
            "name": "wait", "arguments": '{"seconds": 0}',
        }}])
        self.assertEqual(tool, {"role": "tool", "tool_call_id": "w", "content": "等待结束"})

    def _prepare_wait_planner(self) -> SimpleNamespace:
        self.enterContext(patch.object(self.engine, "steering", False))
        module = "maibot.src.maisaka.reasoning_engine."
        self.enterContext(patch(module + "get_instance_root", return_value=self.plugin.data_dir))
        self.enterContext(patch(module + "supports_modality", return_value=False))
        self.enterContext(patch.object(self.engine, "_host_tools", return_value={}))
        provider = SimpleNamespace()
        self.enterContext(patch.object(self.engine, "_resolve_provider", return_value=provider))
        self.enterContext(patch.object(self.engine, "_build_planner_injected_user_messages", return_value=[]))
        self.enterContext(patch.object(self.engine.chat_loop_service, "_resolve_persona_prompt", return_value=""))
        return provider

    async def test_new_message_replans_before_wait_and_bare_wait_discards_entire_batch(self) -> None:
        provider = self._prepare_wait_planner()
        entry = {"message_id": "2", "text": "先这样", "_session_message": SessionMessage(
            session_id=CHAT, message_id="2", received_at=datetime(2025, 5, 9, 23, 59, 59).timestamp(),
        )}
        arrived = {"message_id": "3", "text": "改个时间", "_ready": asyncio.Event(), "_session_message": SessionMessage(
            session_id=CHAT, message_id="3", received_at=datetime(2025, 5, 10, 0, 0, 2).timestamp(),
            platform="Mock", bot_user_id="42", raw_message=MessageSequence([
                AtComponent("42", "群里的新昵称"), AtComponent("100", "别人的昵称"),
                AtComponent("42", "配置昵称", uses_configured_bot_nickname=True),
            ]),
        )}
        arrived["_ready"].set()

        async def chat(**kwargs):
            if provider.text_chat.await_count == 1:
                self.runtime.pending.append(arrived)
                return LLMResponse("assistant", "旧决定", tools_call_name=["wait"], tools_call_ids=["skip"],
                                   tools_call_args=[{"seconds": 10}])
            return LLMResponse("assistant", "不能发送", tools_call_name=["reply", "wait"],
                               tools_call_args=[{"chat_anlyze": "准备回复"}, {}], tools_call_ids=["r", "end"])

        provider.text_chat = AsyncMock(side_effect=chat)
        execute = self.enterContext(patch.object(self.engine, "_execute_tool_calls", wraps=self.engine._execute_tool_calls))
        decision = await self.engine._run_planner_loop(self.event, CHAT, [entry])
        self.assertFalse(decision[SHOULD_REPLY])
        self.assertEqual(decision["cycle_end_reason"], "planner_no_tool_end")
        self.assertEqual(provider.text_chat.await_count, 2)
        first, second = [call.kwargs["system_prompt"] for call in provider.text_chat.await_args_list]
        self.assertNotIn("群里的新昵称", first)
        self.assertEqual(second.count("群里的新昵称"), 1)
        self.assertNotIn("别人的昵称", second)
        self.assertNotIn("配置昵称", second)
        self.assertEqual(self.runtime._bot_platform_nickname, "群里的新昵称")
        self.assertEqual(self.runtime.planner_request_snapshot.system_prompt, second)
        self.assertEqual(self.plugin.runtime_of("Mock:GroupMessage:B")._bot_platform_nickname, "")
        contexts = provider.text_chat.await_args.kwargs["contexts"]
        index = contexts.index({"role": "user", "content": load_prompt("planner_replan").strip()})
        self.assertEqual(contexts[index + 1]["content"], "时间：2025-05-10 00:00:02")
        self.assertIn("改个时间", str(contexts[index + 2]))
        self.assertEqual(str(contexts).count("改个时间"), 1)
        self.assertNotIn("旧决定", str(contexts))
        self.assertEqual(self.runtime.tool_history, {})
        self.assertEqual(self.runtime.pending, [])
        execute.assert_not_awaited()

    async def test_planner_interrupt_retries_without_spending_the_last_round(self) -> None:
        provider = self._prepare_wait_planner()
        self.enterContext(patch.object(self.engine, "max_internal_rounds", 1))
        arrived = {"message_id": "3", "text": "补充信息", "_ready": asyncio.Event()}
        arrived["_ready"].set()

        async def chat(**kwargs):
            if provider.text_chat.await_count == 1:
                self.runtime.pending.append(arrived)
                raise ReqAbortException("收到新消息", partial_output=InterruptedStreamOutput(
                    reasoning="", content="未完成的分析", tool_calls=[{"name": "reply", "arguments": '{"msg_id":'}],
                ))
            return LLMResponse("assistant", "", tools_call_name=["tool_search"], tools_call_ids=["s"],
                               tools_call_args=[{"query": "view_forward_message"}])

        provider.text_chat = AsyncMock(side_effect=chat)
        decision = await self.engine.run_loop(self.event, CHAT, [{"message_id": "2", "text": "原始问题"}])
        self.assertEqual(decision["cycle_end_reason"], "max_rounds")
        self.assertEqual(provider.text_chat.await_count, 2)
        contexts = provider.text_chat.await_args.kwargs["contexts"]
        self.assertEqual(str(contexts).count("补充信息"), 1)
        partial = next(i for i, msg in enumerate(contexts) if "未完成的分析" in str(msg))
        self.assertEqual(contexts[partial]["role"], "assistant")
        self.assertIn("[已接收的正文片段]\n未完成的分析", contexts[partial]["content"])
        self.assertIn("[未执行的工具调用片段：reply]", contexts[partial]["content"])
        self.assertNotIn("tool_calls", contexts[partial])
        self.assertIn("补充信息", str(contexts[partial + 1]))
        trace = PlannerTraceStore(self.plugin.data_dir).read_trace(self.event.get_extra("maibot_trace_id"))
        self.assertEqual([r["cycle_end_reason"] for r in trace["rounds"]], ["planner_interrupted", "max_rounds"])
        self.assertEqual(trace["rounds"][1]["tool_results"][0]["call_id"], "s")

    async def test_repeated_plans_keep_tool_receipts_and_remind_after_three_waits(self) -> None:
        provider = self._prepare_wait_planner()
        provider.text_chat = AsyncMock(side_effect=[
            LLMResponse("assistant", "先听听大家的意见", tools_call_name=["wait"], tools_call_ids=[f"w{index}"],
                        tools_call_args=[{"seconds": 0}] if index < 3 else [{}]) for index in range(4)
        ])
        decision = await self.engine._run_planner_loop(self.event, CHAT, [{"message_id": "2", "text": "再等等"}])
        self.assertEqual(decision["cycle_end_reason"], "planner_no_tool_end")
        requests = [call.kwargs["contexts"] for call in provider.text_chat.await_args_list]
        self.assertEqual(len(requests), 4)
        self.assertIn("我应该根据我上面思考的内容进行反思", str(requests[2]))
        reminder = load_prompt("maisaka_wait_reminder").strip()
        self.assertNotIn(reminder, str(requests[2]))
        self.assertIn(reminder, str(requests[3]))
        self.assertEqual(self.runtime._consecutive_wait_count, 0)
        history = self.runtime.tool_history["2"]
        self.assertEqual([item["tool_call_id"] for item in history if item["role"] == "tool"], ["w0", "w1", "w2"])
        trace = PlannerTraceStore(self.plugin.data_dir).read_trace(self.event.get_extra("maibot_trace_id"))
        self.assertEqual({item["logical_turn_id"] for item in history if item["role"] == "assistant"},
                         {trace["logical_turn_id"]})

    async def test_wait_completion_is_a_paired_receipt_before_new_messages(self) -> None:
        provider = self._prepare_wait_planner()
        provider.text_chat = AsyncMock(side_effect=[
            LLMResponse("assistant", "", tools_call_name=["wait", "reply"], tools_call_args=[{"seconds": 0}, {}],
                        tools_call_ids=["t1", "cancelled"]),
            LLMResponse("assistant", "", tools_call_name=["wait"], tools_call_args=[{}], tools_call_ids=["t2"]),
        ])
        request = self.enterContext(patch.object(self.engine, "_request_planner", wraps=self.engine._request_planner))
        entry = {"message_id": "2", "sender_id": "甲", "text": "再等等"}
        arrived = {"message_id": "3", "sender_id": "乙", "text": "补充消息", "_ready": asyncio.Event()}
        arrived["_ready"].set()
        wait = self.runtime.wait_for_wake

        async def arrive_during_wait(seconds, **kwargs):
            self.runtime.pending.extend([arrived, arrived])
            return await wait(seconds, **kwargs)

        completed = self.enterContext(patch.object(
            self.engine, "_build_wait_completed_message", wraps=self.engine._build_wait_completed_message,
        ))

        async def finish_debounce():
            self.runtime._pending_wait_started_at -= 2

        self.enterContext(patch.object(self.runtime, "_wait_for_message_quiet_period", side_effect=finish_debounce))
        self.enterContext(patch.object(self.runtime, "wait_for_wake", side_effect=arrive_during_wait))
        batch = [entry]
        decision = await self.engine._run_planner_loop(self.event, CHAT, batch)
        self.assertEqual(batch, [entry])
        self.assertFalse(decision[SHOULD_REPLY])
        self.assertEqual(request.await_count, 2)
        first, second = [call.args[3] for call in request.await_args_list]
        self.assertNotIn("补充消息", str(first))
        self.assertEqual(str(second).count("补充消息"), 1)
        recent = request.await_args.args[5].chat_history
        self.assertEqual(str(recent).count("补充消息"), 1)
        self.assertNotIn("[等待结束]", str(recent))
        self.assertEqual(str(second).count("[等待结束]"), 1)
        index = next(i for i, msg in enumerate(second) if msg["role"] == "tool")
        self.assertEqual(second[index]["tool_call_id"], "t1")
        self.assertIn('"has_new_messages": true', second[index]["content"])
        self.assertGreaterEqual(completed.call_args.kwargs["elapsed_seconds"], 2)
        self.assertIsNone(self.runtime._pending_wait_tool_call_id)
        self.assertIn("补充消息", str(second[index + 1]))
        self.assertNotIn("cancelled", str(second))
        self.assertEqual(self.runtime.tool_history["2"][-1], {**second[index], "tool_name": "wait", "success": True})
        self.assertNotIn("tool_name", second[index])
        self.assertNotIn("success", second[index])
        self.assertNotIn("3", self.runtime.tool_history)
        self.assertNotIn("t2", str(self.runtime.tool_history))
        self.assertNotIn("logical_turn_id", str(second))
        trace = PlannerTraceStore(self.plugin.data_dir).read_trace(self.event.get_extra("maibot_trace_id"))
        self.assertNotIn("补充消息", str(trace["initial_contexts"]))
        self.assertEqual(trace["rounds"][0]["tool_results"][0]["result"]["content"], second[index]["content"])

    async def test_session_scheduler_isolates_backoff_and_forced_turns_across_reload(self) -> None:
        group = self.runtime._message_turn_scheduler
        other = self.plugin.runtime_of("Mock:GroupMessage:B")._message_turn_scheduler
        private = self.plugin.runtime_of("Mock:FriendMessage:A")._message_turn_scheduler
        message = SessionMessage(message_id="same", processed_plain_text="在吗？")
        entry = {"message_id": message.message_id, "_session_message": message}
        group.record_cycle_result("planner_no_tool_end")
        group.record_cycle_result("tool_pause:wait")
        self.plugin.reload_settings()
        self.assertIs(group, self.plugin.runtime_of(CHAT)._message_turn_scheduler)
        self.assertEqual(group._evaluate_scene([message], 1.0).decision, "delay")
        self.assertTrue(other._evaluate_scene([message], 1.0).should_trigger)
        self.assertTrue((await private.schedule_message_turn([entry])).should_trigger)
        self.assertFalse((await private.schedule_message_turn([])).should_trigger)
        with patch.object(global_config.chat.reply_timing, "inevitable_at_reply", True):
            mention = replace(message, is_at=True)
            self.runtime.scene.update_message_trigger(self.runtime, mention)
            forced = dict(entry, _session_message=mention)
            for _ in range(2):
                self.assertTrue((await group.schedule_message_turn([forced])).should_trigger)
        self.assertEqual(len(group._dynamic_reply_gate._gate._forced_expectations), 1)
        self.assertFalse(other._dynamic_reply_gate._gate._forced_expectations)
        group.record_cycle_result("planner_no_tool_end")
        group.record_cycle_result("tool_pause:wait")
        self.assertEqual(group._evaluate_scene([message], 1.0).decision, "delay")
        self.assertNotEqual(group._evaluate_scene([message] * 6, 1.0).decision, "delay")
        group.reset_backoff()
        self.assertEqual(group._idle_backoff.get_delay_seconds(1), 0)

    async def test_backoff_wake_merges_ready_mentions_into_the_actual_planner_batch(self) -> None:
        group = self.runtime._message_turn_scheduler
        backoff = self.enterContext(patch.object(group._idle_backoff, "get_delay_seconds", return_value=60.0))
        self.enterContext(patch.object(global_config.chat.reply_timing, "mentioned_bot_reply", True))
        self.enterContext(patch.object(global_config.bot, "nickname", "麦麦"))
        planner = self.enterContext(patch.object(self.engine, "_run_planner_loop", return_value={SHOULD_REPLY: False}))
        entries = [{"message_id": "1", "_session_message": SessionMessage(message_id="1")}]
        task = asyncio.create_task(self.engine.decide(self.event, CHAT, entries))
        await asyncio.sleep(0)
        backoff.assert_called_once_with(1)
        message = SessionMessage(message_id="2", processed_plain_text="麦麦今天吃饭了吗")
        self.runtime.scene.update_message_trigger(self.runtime, message)
        self.assertTrue(message.is_mentioned)
        self.assertFalse(message.is_at)
        ready = asyncio.Event()
        new = {"message_id": "2", "_session_message": message, "_ready": ready}
        self.runtime.pending.extend([new, new, dict(new, message_id="3", _skip=True)])
        self.runtime._wake.set()
        await asyncio.sleep(0)
        planner.assert_not_awaited()
        ready.set()
        await asyncio.wait_for(task, 2)
        self.assertEqual([entry["message_id"] for entry in entries], ["1", "2"])
        planner.assert_awaited_once_with(self.event, CHAT, entries)
        self.assertFalse(self.runtime.pending)
        self.assertEqual(len(group._dynamic_reply_gate._gate._forced_expectations), 1)

    def test_scene_mentions_use_adapter_flags_account_and_original_text(self) -> None:
        private = self.plugin.runtime_of("Mock:FriendMessage:A")
        message = SessionMessage(platform="qq", bot_user_id="123", processed_plain_text="@<小麦:123>")
        self.assertEqual(self.runtime.scene.detect_mentions(message)[:2], (True, True))
        message.processed_plain_text = "[回复 某人(123)：在吗]，说：你好"
        self.assertEqual(self.runtime.scene.detect_mentions(message)[:2], (True, False))
        message.processed_plain_text = "你好"
        message.message_info = MessageInfo(UserInfo("42", "甲"), additional_config={"at_bot": True})
        self.assertEqual(private.scene.detect_mentions(message), (False, False, 0.0))
        message.message_info.additional_config["is_mentioned"] = 0.4
        self.assertEqual(private.scene.detect_mentions(message), (True, False, 0.4))
        private.scene.update_message_trigger(private, message)
        self.assertFalse(message.is_at)
        self.assertTrue(message.is_mentioned)
        self.assertIn("立即结束", private.scene.finish_debounce(private, message, ""))

    async def test_wait_draws_only_after_quiet_and_keeps_rejected_batch(self) -> None:
        self.enterContext(patch.object(global_config.chat.reply_timing, "message_debounce_mode", "natural"))
        self.enterContext(patch("maibot.astrbot_compat.core.entries.is_command_message", return_value=False))
        draw = self.enterContext(patch("maibot.src.maisaka.scenes.group.scheduling.random.random", side_effect=[0.99, 0.01]))
        window = self.runtime._fixed_message_debouncer
        task = asyncio.create_task(self.runtime.wait_for_wake(100, tool_call_id="call", logical_turn_id="turn"))
        await asyncio.sleep(0)
        self.runtime._pending_wait_started_at -= 50
        for text in ("第一条", "连续补充", "下一批"):
            event = AgentWakeupEvent(context=self.plugin.context, session=self.event.session,
                                     platform_meta=self.event.platform_meta, prompt=text, source="plugin")
            await self.runtime.register_message(event)
            await asyncio.sleep(0)
            self.assertGreater(self.runtime._get_message_quiet_period_remaining_seconds(), 0)
            if text == "连续补充":
                draw.assert_not_called()
                window.finish(now=time.monotonic())
                async with asyncio.timeout(2):
                    while window.deadline is not None:
                        await asyncio.sleep(0)
                draw.assert_called_once_with()
                self.assertFalse(task.done())
        window.finish(now=time.monotonic())
        self.assertTrue(await asyncio.wait_for(task, 2))
        self.assertEqual(draw.call_count, 2)
        self.assertEqual([item["text"] for item in self.runtime.pending], ["第一条", "连续补充", "下一批"])

    async def test_group_wait_draws_once_per_batch_private_resumes_immediately(self) -> None:
        scheduler = self.runtime._message_turn_scheduler
        self.runtime._pending_wait_started_at = 100.0
        self.runtime._pending_wait_seconds = 20.0
        module = "maibot.src.maisaka.scenes.group.scheduling"
        with patch(module + ".time", monotonic=lambda: 110.0), patch(module + ".random.random", return_value=0.07) as draw:
            self.assertTrue(scheduler._resume_wait_on_message())
            self.assertFalse(scheduler._resume_wait_on_message())
            draw.assert_called_once()
            self.assertTrue(self.plugin.runtime_of("Mock:FriendMessage:A")._message_turn_scheduler._resume_wait_on_message())

    def test_quote_window_and_never_precedence(self) -> None:
        counter = self.runtime._quote_counter
        messages = [SessionMessage(
            session_id=CHAT, message_id=str(i), message_info=MessageInfo(UserInfo("42", "甲")), received_at=100.0,
        ) for i in range(101)]
        for message in messages:
            counter.record(message)
        counter.record(messages[0])
        counter.record(replace(messages[-1], message_info=MessageInfo(UserInfo("other", "乙")), received_at=101.0))
        counter.record(SessionMessage(session_id=CHAT, is_notify=True))
        self.assertIsNone(counter.snapshot(messages[0]).target_distance)
        self.assertIsNone(counter.snapshot(replace(messages[0])))
        snapshot = counter.snapshot(replace(messages[1]), now=datetime.fromtimestamp(102.0))
        self.assertEqual((snapshot.target_distance, snapshot.previous_burst, snapshot.previous_seconds), (99, 16, 2.0))
        other = self.plugin.runtime_of("Mock:GroupMessage:B")._quote_counter
        with self.assertRaisesRegex(ValueError, "其他会话"):
            other.record(messages[1])
        with self.assertRaisesRegex(ValueError, "当前会话"):
            other.snapshot(messages[1])
        self.assertIsNone(other.snapshot(SessionMessage(session_id=other.session_id, message_id="1")))
        entry = {"message_id": "0", "text": "旧消息", "_session_message": messages[0]}
        with patch.object(global_config.chat.reply_style, "group_quote_frequency", "never"):
            self.runtime.prepare_reply(self.event, {"reply_message_id": "0"}, entry, [entry], 2)
        state = self.plugin.handover.state_of(self.event)
        self.plugin.handover.apply_quote(self.event, state, "正文")
        self.assertFalse(state["should_quote"])
        state["quote_frequency"] = "occasionally"
        self.plugin.handover.apply_quote(self.event, state, "正文")
        self.assertTrue(state["should_quote"])

    async def test_batch_awaits_pipeline_and_collects_new_arrivals_until_it_exits(self) -> None:
        self.enterContext(patch.object(global_config.chat.reply_timing, "message_debounce_mode", "off"))
        self.enterContext(patch("maibot.astrbot_compat.core.entries.is_command_message", return_value=False))
        self.enterContext(patch.object(self.runtime, "_save", new=AsyncMock()))
        self.engine.decide = AsyncMock(side_effect=[{SHOULD_REPLY: True}, {SHOULD_REPLY: False}, {SHOULD_REPLY: False}])
        handed_over = asyncio.Event()
        finish = asyncio.Event()

        async def pipeline(event):
            runtime = self.plugin.runtime_of(event.unified_msg_origin)
            await runtime.register_message(event)
            if not event.is_stopped():
                handed_over.set()
                await finish.wait()

        leader = asyncio.create_task(pipeline(self.event))
        await asyncio.wait_for(handed_over.wait(), 2)
        self.assertTrue(self.runtime.is_locked())
        events = [AgentWakeupEvent(context=self.plugin.context, session=MessageSession.from_str(session),
                                  platform_meta=self.event.platform_meta, prompt=text, source="plugin")
                  for session, text in [(CHAT, "第二条"), (CHAT, "第三条"), (CHAT, "第四条"),
                                        ("Mock:GroupMessage:B", "其他群")]]
        waiting = asyncio.create_task(pipeline(events[0]))
        await asyncio.sleep(0)
        await pipeline(events[1])
        await pipeline(events[2])
        self.assertFalse(waiting.done())
        self.engine.decide.assert_awaited_once()
        self.assertEqual(len(self.plugin.handover.state_of(self.event)["batch"]), 1)
        await asyncio.wait_for(pipeline(events[3]), 2)
        self.assertEqual(self.engine.decide.await_count, 2)
        finish.set()
        await asyncio.wait_for(asyncio.gather(leader, waiting), 2)
        self.assertEqual(self.engine.decide.await_count, 3)
        self.assertEqual([item["text"] for item in self.engine.decide.await_args.args[2]], ["第二条", "第三条", "第四条"])
        self.assertTrue(all(event.is_stopped() for event in events))
        self.assertFalse(self.runtime.is_locked())
        self.assertIsNone(self.runtime.batch)

    async def test_cancelled_reply_releases_next_batch_even_without_send_hook(self) -> None:
        self.enterContext(patch.object(global_config.chat.reply_timing, "message_debounce_mode", "off"))
        self.enterContext(patch("maibot.astrbot_compat.core.entries.is_command_message", return_value=False))
        self.enterContext(patch.object(self.runtime, "_save", new=AsyncMock()))
        self.engine.decide = AsyncMock(side_effect=[{SHOULD_REPLY: True}, {SHOULD_REPLY: False}])
        started = asyncio.Event()

        async def reply():
            await self.runtime.register_message(self.event)
            started.set()
            await asyncio.Event().wait()

        first = asyncio.create_task(reply())
        await asyncio.wait_for(started.wait(), 2)
        self.assertTrue(self.runtime.is_locked())
        new = AgentWakeupEvent(context=self.plugin.context, session=self.event.session, platform_meta=self.event.platform_meta,
                               prompt="下一条", source="plugin")
        second = asyncio.create_task(self.runtime.register_message(new))
        await asyncio.sleep(0)
        first.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await first
        await asyncio.wait_for(second, 2)
        self.assertEqual(self.engine.decide.await_count, 2)
        self.assertFalse(self.runtime.is_locked())

    async def test_pending_batch_waits_for_quiet_and_consumes_each_window(self) -> None:
        self.enterContext(patch.object(global_config.chat.reply_timing, "message_debounce_mode", "natural"))
        self.enterContext(patch("maibot.astrbot_compat.core.entries.is_command_message", return_value=False))
        self.enterContext(patch.object(self.runtime, "_save", new=AsyncMock()))
        window = self.runtime._fixed_message_debouncer
        deciding = asyncio.Event()
        arrived = asyncio.Event()

        async def decide(event, session, entries):
            if len(entries) == 1:
                deciding.set()
                await arrived.wait()
                return {SHOULD_REPLY: event.get_extra("test_reply")}
            return {SHOULD_REPLY: False}

        self.engine.decide = AsyncMock(side_effect=decide)
        for should_reply in (False, True):
            deciding.clear()
            arrived.clear()
            events = [AgentWakeupEvent(context=self.plugin.context, session=self.event.session,
                                      platform_meta=self.event.platform_meta, prompt=text, source="plugin")
                      for text in ["开批", "连续一", "连续二"]]
            events[0].set_extra("test_reply", should_reply)
            first = asyncio.create_task(self.runtime.register_message(events[0]))
            await asyncio.sleep(0)
            self.assertGreater(self.runtime._get_message_quiet_period_remaining_seconds(), 0)
            window.finish(now=time.monotonic())
            await asyncio.wait_for(deciding.wait(), 2)
            await self.runtime.register_message(events[1])
            arrived.set()
            await asyncio.sleep(0)
            self.assertFalse(first.done())
            self.assertGreater(self.runtime._get_message_quiet_period_remaining_seconds(), 0)
            await self.runtime.register_message(events[2])
            window.finish(now=time.monotonic())
            await asyncio.wait_for(first, 2)
            await asyncio.wait_for(self.runtime._reply_finished.wait(), 2)
            self.assertIsNone(window.deadline)
            if should_reply:
                batch = self.plugin.handover.state_of(events[0])["batch"]
                self.assertEqual([item["text"] for item in batch], ["开批", "连续一", "连续二"])
            else:
                batch = self.engine.decide.await_args.args[2]
                self.assertEqual([item["text"] for item in batch], ["连续一", "连续二"])
            self.assertFalse(self.runtime.is_locked())

    async def test_settings_reload_keeps_open_window_and_disable_wakes_leader(self) -> None:
        window = self.runtime._fixed_message_debouncer
        now = time.monotonic()
        window.observe(author="a", is_bare_image=True, is_pure_emoji=False, at_bot=False,
                       received_at=100, wall_time=100, now=now)
        deadline = window.deadline
        waiting = asyncio.create_task(self.runtime._wait_for_message_quiet_period())
        await asyncio.sleep(0)
        with patch.dict(self.plugin.settings._config["webui_config"], features_debounce_max_seconds=6):
            self.plugin.reload_settings()
            self.assertIs(self.runtime._fixed_message_debouncer, window)
            self.assertEqual(window.deadline, deadline)
            self.assertEqual(global_config.chat.reply_timing.debounce_max_seconds, 6)
            self.assertFalse(waiting.done())
            self.plugin.settings._config["webui_config"]["features_debounce_mode"] = "off"
            self.plugin.reload_settings()
            await asyncio.wait_for(waiting, 1)
            self.assertIsNone(window.deadline)

    def test_debounce_limits_use_original_arrival_even_for_late_mentions(self) -> None:
        window = self.runtime._fixed_message_debouncer
        window.observe(author="a", is_bare_image=True, is_pure_emoji=False, at_bot=False,
                       received_at=20, wall_time=20, now=10, batch_limit=3)
        self.assertEqual(window.deadline, 13)
        window.observe(author="b", is_bare_image=False, is_pure_emoji=False, at_bot=True,
                       received_at=19, wall_time=21, now=11, mention_limit=0.5)
        self.assertEqual(window.deadline, 9.5)
        window.observe(author="b", is_bare_image=False, is_pure_emoji=False, at_bot=False,
                       received_at=22, wall_time=22, now=12)
        self.assertEqual(window.deadline, 9.5)

    async def test_image_cache_rebinds_host_file_without_renaming_or_rescanning(self) -> None:
        root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(image_path, "HOST_MEDIA_ROOT", root))
        engine = create_engine(f"sqlite:///{root / 'images.db'}")
        self.addCleanup(engine.dispose)
        DB_REGISTRY.metadata.create_all(engine)
        self.enterContext(patch.multiple(database, _db_initialized=True,
                                         SessionLocal=sessionmaker(bind=engine, class_=Session, expire_on_commit=False)))
        source = root / "first.tmp"
        PILImage.new("RGB", (12, 5), "red").save(source, format="PNG")
        payload = source.read_bytes()
        digest = hashlib.sha256(payload).hexdigest()
        manager = self.plugin.image_manager
        describe = AsyncMock(return_value="一块红色")
        sync = AsyncMock()
        self.enterContext(patch.multiple(manager, _vlm_ready=lambda: False, _describe=describe, _sync_description=sync))
        self.assertEqual(await manager.get_image_description(image_bytes=payload, source_path=source), "")
        self.assertEqual(manager._get_image_record(digest).full_path, source.name)
        self.assertTrue(source.exists())
        second = root / "second.tmp"
        second.write_bytes(payload)
        with patch.object(manager, "_vlm_ready", return_value=True):
            await manager.get_image_description(image_bytes=payload, source_path=second, wait_for_build=False)
            await manager.get_image_description(image_bytes=payload, source_path=second, wait_for_build=False)
            await manager.shutdown()
        self.assertEqual(describe.await_count, 1)
        self.assertEqual(describe.await_args.args[1:], (payload, "png"))
        sync.assert_awaited_once_with(digest, "[图片：一块红色]")
        self.assertEqual(await manager.get_image_description(image_hash=digest), "一块红色")
        record = manager._get_image_record(digest)
        self.assertEqual((record.query_count, record.full_path), (2, second.name))
        second.unlink()
        with database.get_db_session() as session:
            record.no_file_flag = True
            record.is_registered = True
            session.add(record)
            session.add(Images(image_type=ImageType.EMOJI, description="开心", full_path="sticker.png",
                               image_hash=digest, is_registered=True))
        manager.cleanup_legacy_image_registration_records()
        with database.get_db_session() as session:
            rows = session.exec(select(Images).order_by(Images.id)).all()
            self.assertEqual([row.is_registered for row in rows], [False, True])
        self.assertEqual(await manager.get_image_description(image_bytes=payload, source_path=source), "一块红色")
        restored = manager._get_image_record(digest)
        self.assertFalse(restored.no_file_flag)
        self.assertEqual(restored.full_path, source.name)
        self.assertEqual(source.read_bytes(), payload)
        self.assertEqual(describe.await_count, 1)
        with self.assertRaisesRegex(ValueError, "不一致"):
            await manager.get_image_description(image_hash="other", image_bytes=payload, source_path=source)

    async def test_image_memory_sync_propagates_failed_result(self) -> None:
        request = self.enterContext(patch.object(self.plugin.memory_service, "image_memory", return_value={
            "success": False, "error": "描述未绑定",
        }))
        with self.assertRaisesRegex(RuntimeError, "描述未绑定"):
            await self.plugin._sync_image_description("digest", "[图片：小猫]")
        request.assert_awaited_once_with(action="describe", content_hash="digest", text="[图片：小猫]")

    async def test_emoji_cleanup_uses_independent_interval_and_disabled_poll(self) -> None:
        sleep = AsyncMock(side_effect=asyncio.CancelledError)
        self.enterContext(patch.object(emoji_cache_cleanup, "asyncio", SimpleNamespace(sleep=sleep)))
        run = self.enterContext(patch.object(emoji_cache_cleanup, "run_emoji_cache_cleanup"))
        for enabled, hours, seconds in ((True, 2.5, 9000), (True, 0, 60), (False, 6, 300)):
            with patch.dict(self.plugin.settings._config["webui_config"], features_emoji_check_interval=3,
                            features_emoji_cache_cleanup_enabled=enabled, features_emoji_cache_check_hours=hours):
                self.plugin.reload_settings()
                run.reset_mock()
                with self.assertRaises(asyncio.CancelledError):
                    await emoji_cache_cleanup.periodic_emoji_cache_cleanup(self.plugin.emoji_manager)
                sleep.assert_awaited_with(seconds)
                if enabled:
                    run.assert_called_once_with(self.plugin.emoji_manager, global_config.emoji.cache_cleanup)
                else:
                    run.assert_not_called()

    async def test_image_cleanup_uses_independent_cutoffs(self) -> None:
        with patch.dict(self.plugin.settings._config["webui_config"], features_image_cache_cleanup_enabled=True,
                        features_image_cache_retention_days=3, features_image_cache_no_file_retention_days=27):
            self.plugin.reload_settings()
            cleanup = image_cache_cleanup
            clock = SimpleNamespace(to_thread=asyncio.to_thread, sleep=AsyncMock(side_effect=asyncio.CancelledError))
            self.enterContext(patch.object(cleanup, "asyncio", clock))
            files = self.enterContext(patch.object(cleanup, "_cleanup_tracked_image_files",
                                                   return_value=cleanup.ImageCacheCleanupResult()))
            self.enterContext(patch.object(cleanup, "_cleanup_orphan_image_files",
                                           return_value=cleanup.ImageCacheCleanupResult()))
            records = self.enterContext(patch.object(cleanup, "_cleanup_no_file_results",
                                                     return_value=cleanup.ImageCacheCleanupResult()))
            with self.assertRaises(asyncio.CancelledError):
                await cleanup.periodic_image_cache_cleanup()
            for stage, days in ((files, 3), (records, 27)):
                args = stage.call_args.kwargs
                self.assertEqual(args["now"] - args["cutoff_time"], timedelta(days=days))

    async def test_emoji_replacement_uses_configured_template(self) -> None:
        with patch.dict(self.plugin.settings._config["webui_config"],
                        prompt_emoji_replace_prompt="选图：{{description}}，已注册 {{emoji_num}} 张"):
            self.plugin.reload_settings()
            manager = self.plugin.emoji_manager
            manager.complete = AsyncMock(return_value="取消注册编号1")
            manager.store.upsert_emoji("new", "new.png", content_tags=["猫"])
            manager.store.upsert_emoji("old", "old.png", registered=True)
            replaced = await manager.replace_an_emoji_by_llm(
                manager.store.get_emoji("new"), manager.store.list_emojis(registered_only=True),
            )
            manager.complete.assert_awaited_once_with("选图：猫，已注册 1 张")
            self.assertTrue(replaced)
            self.assertTrue(manager.store.get_emoji("new")["registered"])
            self.assertFalse(manager.store.get_emoji("old")["registered"])
        self.plugin.reload_settings()

    async def test_planner_images_follow_their_messages_without_entering_history(self) -> None:
        provider = self._prepare_wait_planner()
        ref = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
        entry = {"message_id": "2", "text": "第一张[图片]", "unrecognized_images": [Image(file=ref)]}
        arrived = {"message_id": "3", "text": "第二张[图片]", "unrecognized_images": [Image(file=ref)],
                   "_ready": asyncio.Event()}
        arrived["_ready"].set()

        async def chat(**kwargs):
            if provider.text_chat.await_count == 1:
                self.runtime.pending.append(arrived)
            return LLMResponse("assistant", "", tools_call_name=["wait"], tools_call_args=[{}], tools_call_ids=["w"])

        module = "maibot.src.maisaka.reasoning_engine."
        self.enterContext(patch(module + "supports_modality", return_value=True))
        self.enterContext(patch.object(global_config.visual, "max_image_num", 1))
        provider.text_chat = AsyncMock(side_effect=chat)
        request = self.enterContext(patch.object(self.engine, "_request_planner", wraps=self.engine._request_planner))
        await self.engine.run_loop(self.event, CHAT, [entry])
        self.assertEqual(provider.text_chat.await_count, 2)
        for label, call in zip(("第一张", "第二张"), provider.text_chat.await_args_list, strict=True):
            contexts = call.kwargs["contexts"]
            images = [(msg, part) for msg in contexts if isinstance(msg["content"], list)
                      for part in msg["content"] if part["type"] == "image_url"]
            self.assertEqual(len(images), 1)
            msg, image = images[0]
            self.assertIn(label, msg["content"][0]["text"])
            self.assertTrue(image["image_url"]["url"].startswith("data:image/"))
            self.assertNotIn("_no_save", image)
        self.assertEqual(str(contexts).count("[图片]"), 2)
        trace = PlannerTraceStore(self.plugin.data_dir).read_trace(self.event.get_extra("maibot_trace_id"))
        self.assertNotIn("data:image/", str(trace))
        self.assertNotIn("image_url", str(request.await_args.args[5].chat_history))
        self.assertNotIn("image_url", str(self.runtime.planner_request_snapshot.contexts))

    async def test_text_planner_and_recognized_images_skip_raw_image_loading(self) -> None:
        provider = self._prepare_wait_planner()
        provider.text_chat = AsyncMock(return_value=LLMResponse(
            "assistant", "", tools_call_name=["wait"], tools_call_args=[{}], tools_call_ids=["w"],
        ))
        load = self.enterContext(patch("maibot.astrbot_compat.core.entries.image_content_blocks"))
        for visual in (False, True):
            with patch("maibot.src.maisaka.reasoning_engine.supports_modality", return_value=visual):
                text = "[图片]<image_content>一只猫</image_content>" if visual else "[图片]"
                entry = {"message_id": "2", "text": text, "unrecognized_images": [] if visual else [Image(file="a")]}
                await self.engine.run_loop(self.event, CHAT, [entry])
                contexts = provider.text_chat.await_args.kwargs["contexts"]
                self.assertIn(text, str(contexts))
                self.assertNotIn("image_url", str(contexts))
        load.assert_not_awaited()

    async def test_request_image_is_temporary_and_history_is_text_only(self) -> None:
        ref = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
        old = {"role": "user", "content": [{"type": "image_url", "image_url": {"url": ref}}]}
        entry = {"message_id": "2", "text": "[图片]", "sender_id": "A", "sender": "甲",
                 "blocks": [{"type": "text", "text": "[图片]"}, {"type": "text", "text": "消息id：2"}],
                 "unrecognized_images": [Image(file=ref)], "image_hashes": ["digest"]}
        self.runtime.prepare_reply(self.event, {}, entry, [entry], 0)
        req = ProviderRequest(prompt="[图片]", contexts=[old], image_urls=[ref])
        await self.plugin.handover.inject(self.event, req, self.plugin.handover.state_of(self.event))
        self.assertEqual(req.image_urls, [])
        self.assertNotIn("image_url", str(req.contexts))
        self.assertIn("image_url", str(old))
        current = Message.model_validate(await req.assemble_context())
        working = dump_messages([current], include_temporary=True)
        self.assertIn("data:image", str(working))
        saved = persistent_messages(working)
        self.assertNotIn("image_url", str(saved))
        self.assertIn("消息id：2", str(saved))
        self.history.extend(saved)
        self.manager.update_conversation = AsyncMock()
        self.enterContext(patch.object(self.plugin.image_manager, "await_description", return_value="小猫"))
        await self.runtime.maintain_history([entry], "cid")
        self.assertEqual(len(self.plugin._image_tasks), 1)
        await asyncio.gather(*self.plugin._image_tasks)
        self.assertFalse(self.plugin._image_tasks)
        updated = self.manager.update_conversation.await_args.kwargs["history"]
        self.assertIn("<image_content>小猫</image_content>", str(updated[-1]))
        self.assertNotIn("image_url", str(updated))

    async def test_reply_maintenance_waits_for_commit_and_reuses_summary(self) -> None:
        self.enterContext(patch.object(global_config.chat, "max_context_size", 10))
        provider = SimpleNamespace(text_chat=AsyncMock(return_value=LLMResponse("assistant", '{"topics":["话题"]}')))
        self.enterContext(patch.object(self.engine, "_resolve_provider", return_value=provider))
        self.manager.update_conversation = AsyncMock()
        entry = {"message_id": "2", "text": "问题", "sender_id": "A", "sender": "甲", "components": []}
        turn = PlannerTurn(plugin=self.plugin, session_id=CHAT, user_id="A", tool_specs=[], passive_replyer=True)
        turn.set_batch([entry])
        turn.conversation_id = "cid"
        turn.history_source = self.history
        turn.selected_history_indices = {0, 1}
        prefix = [*self.history, {"role": "user", "content": "问题"}]
        tools = ToolSet([FunctionTool(name="wait", description="等待", parameters={})])
        await self.engine.chat_loop_service.chat_loop_step(provider, "系统指令", "行动提醒", prefix, tools, "required", turn=turn)
        provider.text_chat.reset_mock()
        prefix[-1]["content"] = "不能污染快照"
        self.runtime.prepare_reply(self.event, {}, entry, [entry], 0)
        self.plugin.handover.state_of(self.event)["cid"] = "cid"
        self.event.set_result(MessageEventResult(chain=[Plain("答复")], result_content_type=ResultContentType.LLM_RESULT))
        async with session_lock_manager.acquire_lock(CHAT):
            await self.plugin.on_after_message_sent(self.event)
            tasks = list(self.plugin._followups)
            self.assertTrue(tasks)
            await asyncio.sleep(0)
            provider.text_chat.assert_not_awaited()
            self.history.extend({"role": "user", "content": f"消息id：{i}"} for i in range(2, 9))
            self.history.append({"role": "assistant", "content": "刚提交的回复"})
        await asyncio.wait_for(asyncio.gather(*tasks), 2)
        provider.text_chat.assert_awaited_once()
        request = provider.text_chat.await_args.kwargs
        self.assertEqual(request["system_prompt"], "系统指令")
        self.assertEqual(request["contexts"][-1]["content"], "行动提醒")
        self.assertEqual(request["contexts"][-2]["content"], "问题")
        self.assertNotIn("先说这个", request["prompt"])
        self.assertIn("刚提交的回复", request["prompt"])
        self.assertEqual(request["func_tool"].openai_schema(), tools.openai_schema())
        self.assertEqual(request["tool_choice"], "auto")
        self.assertIsNone(self.runtime.planner_request_snapshot)
        saved = self.manager.update_conversation.await_args.kwargs["history"]
        self.assertEqual(len(saved), 6)
        self.assertEqual(saved[-1]["content"], "刚提交的回复")
        self.assertIn("话题", str(saved[0]))

    async def test_silent_group_and_observing_private_apply_their_own_windows(self) -> None:
        self.enterContext(patch.object(global_config.chat, "max_context_size", 40))
        self.enterContext(patch.object(global_config.chat, "max_private_context_size", 60))
        provider = SimpleNamespace(text_chat=AsyncMock(return_value=LLMResponse("assistant", '{"topics":["保留"]}')))
        self.enterContext(patch.object(self.engine, "_resolve_provider", return_value=provider))
        self.engine.decide = AsyncMock(return_value={SHOULD_REPLY: False})
        for session, size, target, silent in [(CHAT, 40, 8, "静默"), ("Mock:FriendMessage:1", 60, 12, "")]:
            runtime = self.plugin.runtime_of(session)
            runtime.silent_reason = MagicMock(return_value=silent)
            if not silent:
                runtime.planner_request_snapshot = ResponseRequest(provider, "系统", [], cid="cid")
            history = [{"role": "user", "content": f"消息id：{i}"} for i in range(size - 1)]
            self.manager.get_conversation.return_value.history = history

            async def save(umo, cid, history):
                self.manager.get_conversation.return_value.history = history

            self.manager.update_conversation = AsyncMock(side_effect=save)
            entry = {"message_id": "new", "sender_id": "1", "sender": "甲", "text": "[图片]", "components": [],
                     "unrecognized_images": [], "blocks": [{"type": "text", "text": "[图片]"},
                     {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
                     {"type": "text", "text": "消息id：new"}]}
            self.assertFalse(await runtime.dispatch(self.event, [entry]))
            saved = self.manager.get_conversation.return_value.history
            self.assertNotIn("base64", str(saved))
            self.assertIn("消息id：new", str(saved[-1]))
            if silent:
                self.assertEqual(len(saved), target)
                provider.text_chat.assert_not_awaited()
                self.engine.decide.assert_not_awaited()
            else:
                self.assertEqual(len(saved), target + 1)
                self.assertIn("保留", str(saved[0]))
                provider.text_chat.assert_awaited_once()

    async def test_compressed_image_path_hash_and_fallback_match(self) -> None:
        root = Path(self.enterContext(TemporaryDirectory()))
        source = root / "input.png"
        data = np.random.default_rng(17).integers(0, 255, (200, 300, 4), dtype=np.uint8)
        data[:80, :80, 3] = 0
        PILImage.fromarray(data).save(source)
        original = source.read_bytes()
        image = Image.fromFileSystem(source)
        event = MagicMock()
        event.get_messages.return_value = [image]
        manager = SimpleNamespace(get_image_description=AsyncMock(return_value=""))
        with patch.multiple(global_config.visual, handle_oversized_images=True, max_image_size_mb=0.02,
                            oversized_image_handle_method="compress"):
            _, images = await process_image_message(event, None, {"image_manager": manager, "image_wait_timeout": 0})
        request = manager.get_image_description.await_args.kwargs
        target = request["source_path"]
        self.assertNotEqual(target, source)
        self.addCleanup(target.unlink, missing_ok=True)
        self.assertEqual(target.read_bytes(), request["image_bytes"])
        self.assertLessEqual(target.stat().st_size, 0.02 * 1024 * 1024)
        self.assertEqual(Path(await images[0].convert_to_file_path()), target)
        self.assertIsNot(image, images[0])
        self.assertEqual(source.read_bytes(), original)
        event.set_extra.assert_called_once_with("maibot_image_hashes", [hashlib.sha256(target.read_bytes()).hexdigest()])
        with PILImage.open(target) as compressed:
            self.assertEqual(compressed.format, "JPEG")
            self.assertTrue(all(value > 245 for value in compressed.getpixel((3, 3))))

    async def test_discard_keeps_image_positions_and_skips_recognition(self) -> None:
        root = Path(self.enterContext(TemporaryDirectory()))
        images = []
        for index, payload in enumerate((b"x" * 2048, b"small")):
            path = root / f"{index}.png"
            path.write_bytes(payload)
            images.append(Image.fromFileSystem(path))
        event = MagicMock()
        event.get_messages.return_value = images
        manager = SimpleNamespace(get_image_description=AsyncMock(return_value=""))
        with patch.multiple(global_config.visual, handle_oversized_images=True, max_image_size_mb=0.001,
                            oversized_image_handle_method="discard"):
            _, retained = await process_image_message(event, None, {"image_manager": manager, "image_wait_timeout": 0})
        self.assertEqual(retained, images[1:])
        manager.get_image_description.assert_awaited_once()
        event.set_extra.assert_called_once_with("maibot_image_hashes", ["", hashlib.sha256(b"small").hexdigest()])

    def test_received_image_limits_and_unrecognized_data(self) -> None:
        payload = b"not an image"
        component = ReceivedImage(None, Path("test.png"), payload, "original", 0)
        for enabled, limit in ((False, 0.00001), (True, 0)):
            with patch.multiple(global_config.visual, handle_oversized_images=enabled, max_image_size_mb=limit,
                                oversized_image_handle_method="discard"):
                images = [component]
                self.assertEqual(process_received_images_in_message(images).discarded_count, 0)
                self.assertEqual(images, [component])
        with patch.multiple(global_config.visual, handle_oversized_images=True, max_image_size_mb=0.00001,
                            oversized_image_handle_method="invalid"):
            with self.assertRaisesRegex(ValueError, "未知的过大图片处理方法"):
                process_received_images_in_message([component])
        self.assertEqual(ImageUtils.compress_image_to_size(payload, 1), payload)

    async def test_image_timeout_leaves_recognition_running_and_backfills_once(self) -> None:
        image = Image(file="example.png")
        pending = SimpleNamespace(component=image, path="example.png", binary_hash="hash", binary_data=b"image")
        module = "maibot.astrbot_compat.event.image_processor."
        self.enterContext(patch(module + "_collect_images", return_value=[pending]))
        self.enterContext(patch(module + "compose_message_text", return_value="[图片]"))
        ready = asyncio.get_running_loop().create_future()
        manager = self.plugin.image_manager
        self.enterContext(patch.object(manager, "get_image_description", return_value=""))

        async def describe(digest):
            return await ready

        self.enterContext(patch.object(manager, "await_description", side_effect=describe))
        text, images = await process_image_message(self.event, None, {"image_manager": manager, "image_wait_timeout": 0.01})
        self.assertEqual((text, images), ("[图片]", [image]))
        self.assertFalse(ready.cancelled())
        ready.set_result("新描述")
        entry = {"message_id": "3", "unrecognized_images": images, "image_hashes": self.event.get_extra("maibot_image_hashes")}
        self.history.append({"role": "user", "content": [{"type": "text", "text": text},
                                                         {"type": "text", "text": "消息id：3"}]})
        self.manager.update_conversation = AsyncMock()
        await self.plugin._fill_image_blocks(CHAT, [entry], "cid")
        saved = self.manager.update_conversation.await_args.kwargs["history"]
        self.manager.get_conversation.return_value.history = saved
        await self.plugin._fill_image_blocks(CHAT, [entry], "cid")
        self.manager.update_conversation.assert_awaited_once()
        self.assertEqual(str(saved).count("新描述"), 1)
        self.assertNotIn("image_url", str(saved))
        manager.get_image_description.assert_awaited_once_with(image_bytes=b"image", source_path="example.png", wait_for_build=False)

    async def test_sent_image_never_persists_binary_on_failure(self) -> None:
        self.manager.update_conversation = AsyncMock()
        self.enterContext(patch.object(self.plugin, "_recognize_sent_image", side_effect=["", "小猫"]))
        await self.plugin._writer_of_sent_images(CHAT, [Image(file="unread"), Image(file="cat")])
        saved = self.manager.update_conversation.await_args.kwargs["history"]
        self.assertNotIn("image_url", str(saved))
        self.assertEqual(saved[-1]["content"][1]["text"], "[图片]")
        self.assertIn("<image_content>小猫</image_content>", str(saved[-1]))

    async def test_forward_tree_survives_expansion_and_batch_merge(self) -> None:
        event = self.event
        inner = Nodes(nodes=[Node(name="乙", content=[Plain("二层内容")])])
        event.message_obj.message = [Node(name="甲", content=[Plain("顶层"), inner]), Forward(id="100")]
        fetch = self.enterContext(patch("maibot.astrbot_compat.utils.forward.OneBotClient.get_forward_msg", side_effect=[
            {"messages": [{"sender": {"card": "丙"}, "message": [
                {"type": "text", "data": {"text": "接口正文"}}, {"type": "forward", "data": {"id": "200"}},
            ]}]},
            {"data": {"messages": [{"type": "node", "data": {"name": "丁", "content": "远端嵌套"}}]}},
        ]))
        self.assertTrue(await expand_forward_components(event))
        self.assertTrue(all(isinstance(part, Plain) for part in event.get_messages()))
        self.assertIn("接口正文", event.message_str)
        self.enterContext(patch("maibot.astrbot_compat.core.entries.is_command_message", return_value=False))
        entry = {"message_id": "new", "_ready": asyncio.Event()}
        await prepare_entry(self.plugin.context, {}, event, entry)
        self.assertNotIn("_skip", entry)
        turn = PlannerTurn(plugin=self.plugin, session_id=CHAT, user_id="甲", event=event, passive_replyer=False,
                           tool_specs=[], deferred_specs=self.engine._deferred_specs({}))
        turn.set_batch([{"message_id": "old"}])
        before = await turn.runtime.execute("view_forward_message", {"msg_id": "new"})
        self.assertFalse(before["success"])
        turn.set_batch([{"message_id": "old"}, entry])
        top = await turn.runtime.execute("view_forward_message", {"msg_id": "new"})
        for text in ("顶层", "接口正文", "path=[0, 0]", "path=[1, 0]"):
            self.assertIn(text, top["content"])
        self.assertNotIn("二层内容", top["content"])
        fetch.assert_awaited_once_with("100")
        for path, text in (([0, 0], "二层内容"), ([1, 0], "远端嵌套"), ([1, 2], "索引 2 超出范围")):
            result = await turn.runtime.execute("view_forward_message", {"msg_id": "new", "path": path})
            self.assertIn(text, result["content"])
        self.assertEqual(fetch.await_count, 2)

    def test_filter_tool_call_items_uses_declared_fields_without_changing_values(self) -> None:
        schemas = {
            "lookup": {
                "$defs": {"a/b~c": {"properties": {"body": {"type": "object"}}}},
                "allOf": [{"$ref": "#/$defs/a~1b~0c"}, {"patternProperties": {"^tag_": {}}}],
                "oneOf": [{"properties": {"name": {}}}, {"properties": {"id": {}}}],
            },
            "open": {"additionalProperties": {"type": "string"}},
            "reply": reply_spec().parameters_schema,
        }
        body = {"nested": {"untouched": "保持正文"}}
        raw = {"body": body, "tag_1": 0, "id": "A", "extra": "未声明"}
        wrapped = {"arguments": json.dumps({"chat_anlyze": "指导", "extra": 1})}
        items = planner_output_items(LLMResponse(
            "assistant", "开始查询", tools_call_name=["lookup", "open", "unknown", "reply"],
            tools_call_args=[raw, {"x": "y"}, raw, wrapped], tools_call_ids=["a", "b", "c", "d"],
            tools_call_extra_content={"a": {"source": "test"}},
        ))
        scope = ProviderScope(1, "mock", "test", "local", "planner")
        replay = ProviderReplayFragment.from_payload(scope, raw)
        items = (items[0], replace(items[1], replay=replay), *items[2:])
        filtered = filter_tool_call_items(items, schemas)
        self.assertIs(filtered[0], items[0])
        self.assertIsNone(filtered[1].replay)
        self.assertIs(items[1].replay, replay)
        self.assertIs(filtered[2], items[2])
        calls = get_response_tool_calls(filtered)
        self.assertEqual(calls[0].materialize_extra_content(), {"source": "test"})
        self.assertEqual([(c.func_name, c.materialize_args(), c.call_id) for c in calls], [
            ("lookup", {"body": body, "tag_1": 0, "id": "A"}, "a"), ("open", {"x": "y"}, "b"),
            ("unknown", {}, "c"), ("reply", {"chat_anlyze": "指导"}, "d"),
        ])
        self.assertEqual(items[1].tool_call.materialize_args(), raw)
        self.assertIn("extra", raw)

    async def test_tool_search_declares_host_tool_for_strict_provider(self) -> None:
        module = "maibot.src.maisaka.reasoning_engine."
        self.enterContext(patch(module + "get_instance_root", return_value=self.plugin.data_dir))
        self.enterContext(patch(module + "supports_modality", return_value=False))
        self.enterContext(patch.object(self.engine, "steering", False))
        self.enterContext(patch.object(self.engine.chat_loop_service, "_resolve_persona_prompt", return_value=""))
        self.enterContext(patch.object(self.engine, "_build_planner_injected_user_messages", return_value=["当前参考"]))
        parameters = {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}
        handler = AsyncMock(return_value="上午十点")
        tools = {
            "find_time": FunctionTool(name="find_time", description="看时间", parameters=parameters, handler=handler),
            "find_city": FunctionTool(name="find_city", description="查城市", parameters={}),
        }
        self.enterContext(patch.object(self.engine, "_host_tools", return_value=tools))

        async def chat(*, func_tool: ToolSet, **kwargs) -> LLMResponse:
            if handler.await_count:
                name, args = "wait", {}
            elif func_tool.get_tool("find_time") is None:
                name, args = "tool_search", {"query": "find_time", "limit": 1}
            else:
                name, args = "find_time", {"city": "上海", "unexpected": "多余字段"}
            return LLMResponse("assistant", "", tools_call_name=[name], tools_call_args=[args], tools_call_ids=[name])

        provider = SimpleNamespace(text_chat=AsyncMock(side_effect=chat))
        self.enterContext(patch.object(self.engine, "_resolve_provider", return_value=provider))
        entry = {"message_id": "2", "text": "上海几点了？"}
        await self.engine._run_planner_loop(self.event, CHAT, [entry])
        self.assertEqual(provider.text_chat.await_count, 3)
        handler.assert_awaited_once_with(self.event, city="上海")
        trace = PlannerTraceStore(self.plugin.data_dir).read_trace(self.event.get_extra("maibot_trace_id"))
        self.assertEqual([r["tool_calls"][0]["name"] for r in trace["rounds"]], ["tool_search", "find_time", "wait"])
        self.assertNotIn("多余字段", str(trace))
        self.assertEqual(trace["rounds"][1]["tool_calls"][0]["arguments"], {"city": "上海"})
        self.assertNotIn("多余字段", str(self.runtime.tool_history))
        search = trace["rounds"][0]["tool_results"][0]["result"]
        self.assertEqual(search["matched_tool_names"], ["find_time"])
        self.assertEqual(search["newly_discovered_tool_names"], ["find_time"])
        self.assertIn("- find_time（本次新发现）", search["content"])
        self.assertNotIn("city", search["content"])
        self.assertNotIn("find_time", trace["system_prompt"])
        self.assertNotIn("find_city:", str(trace["initial_contexts"]))
        self.assertNotIn("find_city:", str(trace["tool_records"]))
        first, second, last = provider.text_chat.await_args_list
        self.assertIs(second.kwargs["func_tool"], last.kwargs["func_tool"])
        self.assertEqual(second.kwargs["func_tool"].get_tool("find_time").parameters, parameters)
        for i, call in enumerate(provider.text_chat.await_args_list):
            self.assertEqual(call.kwargs["system_prompt"], first.kwargs["system_prompt"])
            names = [s["function"]["name"] for s in call.kwargs["func_tool"].openai_schema()]
            self.assertCountEqual(names, [s["name"] for s in trace["rounds"][i]["request"]["tools"]])
            self.assertEqual(names.count("find_time"), int(i > 0))
            self.assertNotIn("find_city", names)
            contexts = call.kwargs["contexts"]
            directories = [m for m in contexts if "以下工具当前未直接暴露" in str(m["content"])]
            self.assertEqual(len(directories), 1)
            directory = directories[0]
            self.assertEqual(directory["role"], "user")
            self.assertIn("find_city:", directory["content"])
            self.assertEqual("find_time:" in directory["content"], i == 0)
            self.assertEqual(contexts[contexts.index(directory) + 1]["content"], "当前参考")

        self.history.append({"role": "user", "content": [{"type": "text", "text": "消息id：2"}]})
        await self.engine._run_planner_loop(self.event, CHAT, [{"message_id": "3", "text": "继续"}])
        self.assertIsNotNone(provider.text_chat.await_args.kwargs["func_tool"].get_tool("find_time"))
        self.history.pop()
        await self.engine._run_planner_loop(self.event, CHAT, [{"message_id": "4", "text": "新话题"}])
        self.assertIsNone(provider.text_chat.await_args.kwargs["func_tool"].get_tool("find_time"))

    async def test_tool_search_keeps_prefix_across_rounds_and_history_trimming(self) -> None:
        self.enterContext(patch.object(global_config.experimental, "tool_search_tail_loading", True))
        self.enterContext(patch.object(self.engine, "steering", False))
        module = "maibot.src.maisaka.reasoning_engine."
        self.enterContext(patch(module + "get_instance_root", return_value=self.plugin.data_dir))
        self.enterContext(patch(module + "supports_modality", return_value=False))
        self.enterContext(patch.object(global_config.a_memorix.plugin, "enabled", True))
        self.enterContext(patch.object(self.engine, "image_memory_enabled", True))
        provider = SimpleNamespace()
        self.enterContext(patch.object(self.engine, "_resolve_provider", return_value=provider))
        self.enterContext(patch.object(self.engine.chat_loop_service, "_resolve_persona_prompt", return_value=""))
        self.enterContext(patch.object(self.engine, "_build_planner_injected_user_messages", return_value=[]))
        self.enterContext(patch.object(self.engine.chat_loop_service, "_tail_user_messages", return_value=[]))
        tools = {name: FunctionTool(name=name, description="看时间", parameters={}) for name in ("find_time", "find_city")}
        tools["find_time"].parameters = {"type": "object", "properties": {"city": {"type": "string"}}}
        tools["find_time"].handler = AsyncMock(return_value="上午十点")
        turn = PlannerTurn(plugin=self.plugin, session_id=CHAT, user_id="甲", passive_replyer=False,
                           tool_specs=[], deferred_specs=self.engine._deferred_specs(tools))
        matches = turn.runtime.search_deferred_tool_specs("find_time", limit=5)
        self.assertEqual([spec.name for spec in matches], ["find_time", "find_city"])
        self.assertEqual(len(turn.runtime.search_deferred_tool_specs("find_", limit=5)), 2)
        self.enterContext(patch.object(self.engine, "_host_tools", return_value=tools))
        stop = LLMResponse("assistant", "", tools_call_name=["wait"], tools_call_args=[{}], tools_call_ids=["w"])
        provider.text_chat = AsyncMock(side_effect=[
            LLMResponse("assistant", "", tools_call_name=["tool_search"], tools_call_args=[{"query": "find_time"}],
                        tools_call_ids=["s"]),
            LLMResponse("assistant", "", tools_call_name=["find_time"],
                        tools_call_args=[{"city": "上海", "unexpected": 42}], tools_call_ids=["t"]),
            stop, stop, stop,
        ])
        request = self.enterContext(patch.object(self.engine, "_request_planner", wraps=self.engine._request_planner))
        self.event.message_obj.message = [Plain("看图"), Image(file="first"), Plain("中间"), Image(file="second")]
        self.enterContext(patch("maibot.astrbot_compat.core.entries.is_command_message", return_value=False))
        entry = {"message_id": "2", "_ready": asyncio.Event()}
        await prepare_entry(self.plugin.context, {}, self.event, entry)
        self.assertEqual(entry["image_paths"], ["1", "3"])
        await self.engine._run_planner_loop(self.event, CHAT, [entry])
        tools["find_time"].handler.assert_awaited_once_with(self.event, city="上海")
        self.assertNotIn("unexpected", str(self.runtime.tool_history))
        self.history.append({"role": "user", "content": entry["blocks"]})
        # 工具注册顺序不参与前缀。
        tools["find_time"] = tools.pop("find_time")
        await self.engine._run_planner_loop(self.event, CHAT, [{"message_id": "3", "text": "继续"}])
        self.history.pop()
        await self.engine._run_planner_loop(self.event, CHAT, [{"message_id": "4", "text": "新话题"}])
        self.assertEqual(request.await_count, 5)
        first = request.await_args_list[0]
        self.assertNotIn("以下工具当前未直接暴露", first.args[1])
        directory = first.args[3][-1]
        self.assertEqual(directory["role"], "user")
        self.assertIn("find_time:", directory["content"])
        self.assertIn("find_city:", directory["content"])
        for i, call in enumerate(request.await_args_list):
            prompt, body, contexts, tool_set = call.args[1:5]
            self.assertEqual(prompt, first.args[1])
            self.assertEqual(json.dumps(tool_set.openai_schema()), json.dumps(first.args[4].openai_schema()))
            self.assertEqual(call.kwargs["tool_choice"], first.kwargs["tool_choice"])
            self.assertIsNone(tool_set.get_tool("find_time"))
            self.assertNotIn("find_time:", prompt)
            self.assertNotIn("find_city:", prompt)
            self.assertEqual((body + str(contexts)).count("以下工具当前未直接暴露"), 1)
            results = [m for m in contexts if m.get("tool_call_id") == "s"]
            self.assertEqual(len(results), int(i in (1, 2, 3)))
            if results:
                content = results[0]["content"]
                payload = json.loads(content if isinstance(content, str) else content[0]["text"])
                self.assertEqual(payload["status"], "loaded")
                self.assertEqual(payload["instruction"], TOOL_LOADED_INSTRUCTION)
                self.assertEqual(payload["matched_tool_names"], ["find_time", "find_city"])
                self.assertEqual(payload["tools"][0]["name"], "find_time")
            self.assertEqual("上午十点" in str(contexts), i in (2, 3))
            if i < 3:
                self.assertIs(tool_set, first.args[4])
                self.assertEqual(contexts[-1], directory)
                self.assertEqual(contexts[:len(first.args[3]) - 1], first.args[3][:-1])
                self.assertIn('"2": ["1", "3"]', body + str(contexts))
        self.assertNotIn("component_path", str(entry["blocks"]))

    async def test_host_error_timeout_and_inline_media_before_condensing(self) -> None:
        error = CallToolResult(isError=True, content=[TextContent(type="text", text="任务没有完成")],
                               structuredContent={"code": 42})
        media = "data:image/png;base64," + "QUJD" * 1024
        tools = {
            "broken": FunctionTool(name="broken", description="", parameters={}, handler=AsyncMock(return_value=error)),
            "slow": FunctionTool(name="slow", description="", parameters={}, execution_timeout=0.01,
                                 handler=lambda event: asyncio.sleep(5)),
            "picture": FunctionTool(name="picture", description="", parameters={},
                                    handler=AsyncMock(return_value=media + "\n图片说明")),
        }
        turn = PlannerTurn(plugin=self.plugin, session_id=CHAT, user_id="甲", event=self.event, passive_replyer=False,
                           tool_specs=[], host_tools=tools, deferred_specs=self.engine._deferred_specs(tools))
        calls = [(name, {}, name) for name in tools]
        results = await self.engine._execute_tool_calls(turn, calls)
        self.assertFalse(results[0]["success"])
        self.assertIn("任务没有完成", results[0]["content"])
        self.assertIn("42", results[0]["content"])
        self.assertFalse(results[1]["success"])
        self.assertIn("超时", results[1]["content"])
        self.assertIn("图片说明", results[2]["content"])
        self.assertNotIn("QUJD", str(results))

    async def test_tool_media_id_survives_condensing_and_readback(self) -> None:
        self.enterContext(patch.object(global_config.capabilities, "tool_result_condense", True))
        self.enterContext(patch.object(global_config.capabilities, "tool_result_condense_threshold", 500))
        provider = SimpleNamespace(text_chat=AsyncMock(return_value=LLMResponse("assistant", "生成了猫图")))
        self.enterContext(patch.object(self.engine, "_resolve_provider", return_value=provider))
        image = SimpleNamespace(type="image", data="iVBORw0KGgo=")
        text = TextContent(type="text", text=("说明" * 400 + "猫" * 200) * 6 + " data:image/png;base64,QUJDRA==")
        tool = FunctionTool(name="draw", description="画图", parameters={},
                            handler=AsyncMock(return_value=SimpleNamespace(content=[text, image])))
        turn = PlannerTurn(plugin=self.plugin, session_id=CHAT, user_id="甲", event=self.event, passive_replyer=False,
                           tool_specs=[{"name": "draw"}, {"name": "read_tool_result"}], host_tools={"draw": tool})
        response = LLMResponse("assistant", "", tools_call_name=["draw"], tools_call_args=[{}])
        call, = get_response_tool_calls(planner_output_items(response))
        other, = get_response_tool_calls(planner_output_items(response))
        self.assertNotEqual(call.call_id, other.call_id)
        calls = [(call.func_name, call.materialize_args(), call.call_id)]
        results = await self.engine._execute_tool_calls(turn, calls)
        result, = await self.engine._condense_outcomes(turn, calls, results)
        self.assertTrue(result["condensed"])
        self.assertIn("media_index=tool_result:" + calls[0][2] + ":0", result["content"])
        self.assertNotIn("QUJDRA", provider.text_chat.await_args.kwargs["prompt"])
        result_id = result["content"].split('result_id="')[1].split('"')[0]
        self.assertNotIn("QUJDRA", tool_result_store.get(CHAT, result_id).content)
        detail = await turn.runtime.execute("read_tool_result", {"result_id": result_id, "keyword": "猫" * 200})
        self.assertLess(len(detail["content"]), 3300)
        self.assertIn("命中 6 处", detail["content"])
        invalid = await turn.runtime.execute("read_tool_result", {"result_id": result_id, "keyword": "猫" * 4000})
        self.assertFalse(invalid["success"])

    async def test_invalid_control_arguments_do_not_stop_the_round(self) -> None:
        turn = PlannerTurn(plugin=self.plugin, session_id=CHAT, user_id="a", tool_specs=build_specs(False, False),
                           passive_replyer=False)
        results = await self.engine._execute_tool_calls(turn, [
            ("wait", {"wait_seconds": 5}, "w"), ("reply", {"chat_anlyze": ["无效"]}, "r"),
            ("reply", {"chat_anlyze": "说明", "seconds": 3}, "r2"), ("wait", {}, "end"),
        ])
        self.assertEqual(len(results), 4)
        self.assertTrue(all(not result["success"] for result in results[:3]))
        self.assertIsNone(turn.reply)
        self.assertTrue(results[-1]["pause"])

    async def test_decision_preserves_continue_and_distinguishes_zero(self) -> None:
        for name, args in (("reply", {"after_reply": "continue"}), ("reply", {"wait_seconds": 30}),
                           ("wait", {}), ("wait", {"seconds": 0})):
            turn = PlannerTurn(plugin=self.plugin, session_id=CHAT, user_id="a", tool_specs=build_specs(False, False),
                               passive_replyer=False)
            if name == "reply":
                args["chat_anlyze"] = "先说一件事"
            await self.engine._execute_tool_calls(turn, [(name, args, "call")])
            if name == "reply":
                decision = await self.engine._decision_of(turn)
                self.assertTrue(decision[SHOULD_REPLY])
                self.assertEqual(decision["wait_seconds"], args.get("wait_seconds"))
                self.assertEqual(decision["after_reply"], args.get("after_reply", "wait"))
            else:
                self.assertEqual(turn.wait_seconds, args.get("seconds"))

    async def test_planner_reuses_only_live_tool_exchanges(self) -> None:
        self.enterContext(patch.object(self.engine, "steering", False))
        module = "maibot.src.maisaka.reasoning_engine."
        self.enterContext(patch(module + "get_instance_root", return_value=self.plugin.data_dir))
        self.enterContext(patch(module + "supports_modality", return_value=False))
        self.enterContext(patch.object(self.engine, "_host_tools", return_value={}))
        provider = SimpleNamespace()
        self.enterContext(patch.object(self.engine, "_resolve_provider", return_value=provider))
        self.enterContext(patch.object(self.engine.chat_loop_service, "_resolve_persona_prompt", return_value=""))
        self.enterContext(patch.object(self.engine, "_build_planner_injected_user_messages", return_value=[]))
        provider.text_chat = AsyncMock(side_effect=[
            LLMResponse("assistant", "", tools_call_name=["wait"], tools_call_args=[{"seconds": 0}], tools_call_ids=["wait2"]),
            LLMResponse("assistant", "", tools_call_name=["wait"], tools_call_args=[{}], tools_call_ids=["stop"]),
        ])
        self.history.extend([
            {"role": "assistant", "tool_calls": [{"id": "host1"}]},
            {"role": "tool", "tool_call_id": "host1", "content": "宿主旧记录"},
        ])
        entry = {"message_id": "2", "text": "链接", "sender_id": "A", "sender": "甲", "components": []}
        await self.engine._run_planner_loop(self.event, CHAT, [entry])
        self.assertIn("2", self.runtime.tool_history)
        self.history.append({"role": "user", "content": "链接\n消息id：2"})
        for restart in (False, True):
            if restart:
                del self.plugin.runtimes[CHAT]
            turn = PlannerTurn(plugin=self.plugin, session_id=CHAT, user_id="甲", tool_specs=[], passive_replyer=False)
            _, contexts = await self.engine.chat_loop_service._build_request_messages(self.event, CHAT, [], MagicMock(), turn)
            self.assertNotIn("宿主旧记录", str(contexts))
            self.assertEqual([m["tool_call_id"] for m in contexts if m["role"] == "tool"],
                             [] if restart else ["wait2"])

    async def test_planner_tool_evidence_reaches_only_current_host_request(self) -> None:
        self.enterContext(patch.object(self.engine, "steering", False))
        module = "maibot.src.maisaka.reasoning_engine."
        self.enterContext(patch(module + "get_instance_root", return_value=self.plugin.data_dir))
        self.enterContext(patch(module + "supports_modality", return_value=False))
        self.enterContext(patch.object(global_config.a_memorix.plugin, "enabled", True))
        self.enterContext(patch.object(global_config.experimental, "passive_replyer", False))
        self.enterContext(patch.object(self.engine, "_host_tools", return_value={}))
        provider = SimpleNamespace()
        self.enterContext(patch.object(self.engine, "_resolve_provider", return_value=provider))
        self.enterContext(patch.object(self.engine.chat_loop_service, "_resolve_persona_prompt", return_value=""))
        self.enterContext(patch.object(self.engine, "_build_planner_injected_user_messages", return_value=[]))
        enqueue = self.enterContext(patch.object(self.plugin.memory_service, "enqueue_feedback_task", return_value={"success": True}))
        self.enterContext(patch.object(self.plugin.memory_service, "search", return_value=MemorySearchResult(hits=[
            MemoryHit("原定周六到南站", metadata={"extra": "额外元数据"}),
        ])))
        provider.text_chat = AsyncMock(side_effect=[
            LLMResponse("assistant", "不应转交的中间文字", tools_call_name=["tool_search", "query_memory"],
                        tools_call_args=[{"query": "view_forward_message"}, {"query": "车站"}], tools_call_ids=["s", "m"]),
            LLMResponse("assistant", "", tools_call_name=["view_forward_message", "reply", "query_memory"],
                        tools_call_args=[{"msg_id": "2"}, {"chat_anlyze": "告知时间地点"}, {"query": "未执行"}],
                        tools_call_ids=["f", "r", "x"]),
        ])
        node = Node(name="站长", content=[Plain("发车时间十点 data:image/png;base64,QUJDRA==")])
        entry = {"message_id": "2", "text": "什么时候", "sender_id": "A", "sender": "甲", "components": [],
                 "forward_roots": [node], "unrecognized_images": [], "blocks": [{"type": "text", "text": "什么时候"}]}
        decision = await self.engine._run_planner_loop(self.event, CHAT, [entry])
        self.assertTrue(decision[SHOULD_REPLY], decision[REASON])
        self.runtime.prepare_reply(self.event, decision, entry, [entry], 0)
        req = ProviderRequest(prompt="什么时候", contexts=[])
        await self.plugin.on_llm_request(self.event, req)
        await self.plugin.on_llm_request(self.event, req)
        current = Message.model_validate(await req.assemble_context())
        working = dump_messages([current], include_temporary=True)
        for text in ("原定周六到南站", "发车时间十点", "车站", "告知时间地点", "【长期记忆检索结果-内部参考】", "模式：search"):
            self.assertEqual(str(working).count(text), 1, working)
            self.assertNotIn(text, str(persistent_messages(working)))
        for text in ("额外元数据", "QUJDRA", "不应转交", "未执行", "tool_search", "回复已安排"):
            self.assertNotIn(text, str(working))
        self.assertNotIn("tool_calls", str(req.contexts))
        self.assertNotIn("长期记忆检索结果-内部参考", str(self.runtime.tool_history))
        trace = PlannerTraceStore(self.plugin.data_dir).read_trace(self.event.get_extra("maibot_trace_id"))
        self.assertNotIn("replyer_memory_reference", str(trace["rounds"]))
        self.assertNotIn("额外元数据", str(trace))
        history = self.runtime.tool_history["2"]
        self.assertEqual([item["tool_call_id"] for item in history if item["role"] == "tool"], ["s", "m", "f", "r", "x"])
        self.assertEqual([call["id"] for call in history[-4]["tool_calls"]], ["f", "r", "x"])
        self.assertFalse(history[-1]["success"])
        self.assertIn("未执行：前面的 reply 已选择 after_reply=wait。", history[-1]["content"])
        self.assertEqual(trace["rounds"][-1]["tool_results"][-1]["call_id"], "x")
        self.assertEqual(trace["tool_records"][-1]["content"], history[-1]["content"])
        self.plugin.memory_service.search.assert_awaited_once()
        enqueue.assert_awaited_once()
        self.assertEqual(enqueue.await_args.kwargs["query_tool_id"], "m")
        self.assertEqual(enqueue.await_args.kwargs["session_id"], CHAT)
        self.assertEqual(enqueue.await_args.kwargs["structured_content"]["query"], "车站")
        state = self.plugin.handover.state_of(self.event)
        self.assertNotIn("reply_tool_results", state)
        self.assertGreater(state["tool_result_chars"], 0)

    async def test_reply_references_are_temporary_after_batch_before_current_message(self) -> None:
        batch = [
            {
                "message_id": mid,
                "sender_id": "A",
                "sender": "甲",
                "text": text,
                "unrecognized_images": [],
                "blocks": [{"type": "text", "text": text}],
            }
            for mid, text in (("2", "上一条原话"), ("3", "当前原话"))
        ]
        self.runtime.prepare_reply(self.event, {REASON: "回答问题"}, batch[-1], batch, 0)
        references = ["黑话释义", "启发式记忆", "历史记忆", "人物画像", "图片记忆"]
        self.enterContext(patch.object(self.engine, "_build_planner_injected_user_messages", return_value=references))
        self.event.set_extra("planner_expressions", [])
        req = ProviderRequest(system_prompt="原有人格", contexts=list(self.history))
        await self.plugin.on_feature_llm_request(self.event, req)
        await self.plugin.on_llm_request(self.event, req)
        await self.plugin.on_expression_llm_request(self.event, req)
        self.assertIn("原有人格", req.system_prompt)
        for text in references:
            self.assertNotIn(text, req.system_prompt)
        self.assertEqual(req.contexts[len(self.history)]["content"], batch[0]["blocks"])
        self.assertEqual(
            req.contexts[len(self.history) + 1 :],
            [{"role": "user", "content": text, "_no_save": True} for text in references],
        )
        messages = load_messages(req.contexts)
        messages.append(Message.model_validate(await req.assemble_context()))
        messages.append(Message(role="assistant", content="真实回复"))
        saved = persistent_messages(dump_messages(messages, include_temporary=True))
        self.assertEqual(
            saved,
            [
                *self.history,
                {"role": "user", "content": batch[0]["blocks"]},
                {"role": "user", "content": batch[1]["blocks"]},
                {"role": "assistant", "content": "真实回复"},
            ],
        )

    async def test_fine_expression_pool_only_selects_eligible_candidates(self) -> None:
        for i in range(11):
            self.plugin.feature_store.upsert_expression(CHAT, "跟风", f"回声{i}", checked=i < 10, modified_by="user")
        self.plugin.feature_store.upsert_expression("other", "跟风", "别群", checked=True, modified_by="user")
        provider = MagicMock(provider_config={"id": "test", "embedding_model": "test"})
        provider.get_dim.return_value = 2
        provider.get_embeddings = AsyncMock(side_effect=lambda texts: [[1., 0.] for _ in texts])
        self.plugin.context.get_all_embedding_providers.return_value = [provider]
        model = AsyncMock(return_value='{"selected_ids":[1,2,3,11,12]}')
        self.enterContext(patch.object(self.plugin.expression_learner, "provider", model))
        self.enterContext(patch.multiple(global_config.expression, expression_checked_only=True,
                                         expression_vector_candidate_pool_size=10, inject_count=2))
        with patch.object(global_config.expression, "use_vector_expression", False):
            self.assertEqual(len(await self.plugin._pick_expressions(CHAT, "接梗")), 2)
            provider.get_embeddings.assert_not_awaited()
            model.assert_not_awaited()
        with patch.object(global_config.expression, "use_vector_expression", True):
            service = self.plugin.expression_vector_service
            with patch.object(service.index, "_calculate_history_backfill_interval", return_value=0):
                service.start(self.plugin.embedding_service)
                await service.index._history_backfill_task
            self.assertEqual(provider.get_embeddings.await_count, 3 + 12)
            selected = await self.plugin._pick_expressions(CHAT, "接梗")
        self.assertEqual([item["id"] for item in selected], [1, 2])
        provider.get_embeddings.assert_awaited_with(["接梗"])
        prompt = model.await_args.kwargs["system_prompt"]
        self.assertNotIn("别群", prompt)
        self.assertNotIn("回声10", prompt)
        model.assert_awaited_once()

    async def test_reply_tool_results_share_a_bounded_temporary_block(self) -> None:
        decision = {REASON: "核对时间", "reply_tool_results": [(f"工具{i}", f"结果{i}：" + "文" * 8000) for i in range(4)]}
        target = {"message_id": "1", "sender": "甲", "text": "问题"}
        self.runtime.prepare_reply(self.event, decision, target, [], 0)
        req = ProviderRequest(prompt="续判", contexts=[])
        await self.plugin.on_llm_request(self.event, req)
        results = [part for part in req.extra_user_content_parts if "本轮工具结果" in part["text"]]
        self.assertEqual(len(results), 1)
        self.assertTrue(results[0]["_no_save"])
        self.assertLessEqual(len(results[0]["text"]), 5600)
        for i in range(4):
            self.assertIn(f"结果{i}", results[0]["text"])

    async def test_send_then_replan_and_bind_host_request(self) -> None:
        entry = {"message_id": "1", "text": "问题", "sender_id": "A", "sender": "甲", "components": []}
        self.runtime.prepare_reply(self.event, {"after_reply": "continue"}, entry, [entry], 0)
        self.plugin.handover.state_of(self.event)["cid"] = "cid"
        self.event.set_result(MessageEventResult(chain=[Plain("先说这个")], result_content_type=ResultContentType.LLM_RESULT))
        self.engine._run_planner_loop = AsyncMock(return_value={
            SHOULD_REPLY: True, REASON: "再说第二件事", "after_reply": "wait", "wait_seconds": None,
        })
        run = SimpleNamespace(result=AsyncMock(return_value=SimpleNamespace(status=TurnStatus.COMPLETED)))
        context = self.plugin.context
        recorded = []

        async def submit(**kwargs):
            event = kwargs["source_event"]
            event.set_extra("agent_metadata", kwargs["metadata"])
            req = ProviderRequest(prompt=kwargs["input_message"][0].text, contexts=list(self.history))
            req.conversation = SimpleNamespace(cid=kwargs["conversation_id"])
            await self.plugin.on_feature_llm_request(event, req)
            await self.plugin.on_llm_request(event, req)
            runner = SimpleNamespace(messages=[Message.model_validate(await req.assemble_context())])
            await self.plugin.on_agent_begin(event, runner)
            recorded.append((req, persistent_messages(dump_messages(runner.messages, include_temporary=True))))
            event.set_result(MessageEventResult(chain=[Plain("第二件事")], result_content_type=ResultContentType.LLM_RESULT))
            await self.plugin.on_after_message_sent(event)
            return run

        context.agent.run_turn = AsyncMock(side_effect=submit)
        self.assertIsNone(self.runtime.followup_task)
        async with session_lock_manager.acquire_lock(CHAT):
            await self.plugin.on_after_message_sent(self.event)
            self.assertIsNone(self.runtime.followup_task)
            finished = SimpleNamespace(run_end_reason="completed")
            await self.plugin.on_agent_done(self.event, finished, object())
            task = self.runtime.followup_task
            self.assertIsNotNone(task)
            await self.plugin.on_agent_done(self.event, finished, object())
            self.assertIs(task, self.runtime.followup_task)
            await asyncio.sleep(0)
            self.engine._run_planner_loop.assert_not_awaited()
        await asyncio.wait_for(task, 2)
        self.assertEqual(len(recorded), 1)
        req, saved = recorded[0]
        self.assertEqual(saved, [])
        self.assertEqual(req.contexts, self.history)
        self.assertIn("再说第二件事", str(req.extra_user_content_parts))
        run.result.assert_awaited_once()
        self.assertIsNone(self.runtime.followup_request)

    async def test_reply_wait_resumes_original_logical_turn_only_for_followup(self) -> None:
        provider = self._prepare_wait_planner()
        self.enterContext(patch.object(global_config.experimental, "passive_replyer", False))
        provider.text_chat = AsyncMock(side_effect=[
            LLMResponse("assistant", "", tools_call_name=["reply"], tools_call_ids=["reply-1"],
                        tools_call_args=[{"chat_anlyze": "先确认", "wait_seconds": 0}]),
            LLMResponse("assistant", "", tools_call_name=["wait"], tools_call_ids=["end"], tools_call_args=[{}]),
            LLMResponse("assistant", "", tools_call_name=["wait"], tools_call_ids=["next"], tools_call_args=[{}]),
        ])
        entry = {"message_id": "1", "text": "问题", "sender_id": "A", "sender": "甲", "components": []}
        decision = await self.engine._run_planner_loop(self.event, CHAT, [entry])
        initial_id = self.runtime.tool_history["1"][0]["logical_turn_id"]
        self.runtime.prepare_reply(self.event, decision, entry, [entry], 0)
        state = self.plugin.handover.state_of(self.event)
        state.update(cid="cid", completed=True, sent=True)
        request = self.enterContext(patch.object(self.engine, "_request_planner", wraps=self.engine._request_planner))
        self.runtime.schedule_followup(self.event, state)
        await asyncio.wait_for(self.runtime.followup_task, 2)
        wake_turn = request.await_args.args[5]
        self.assertEqual(wake_turn.logical_turn_id, initial_id)
        self.assertIn("[等待结束]", str(request.await_args.args[3]))
        self.assertEqual([m["tool_call_id"] for m in request.await_args.args[3] if m["role"] == "tool"], ["reply-1"])
        await self.engine._run_planner_loop(wake_turn.event, CHAT, [{"message_id": "2", "text": "新的话题"}])
        self.assertNotEqual(request.await_args.args[5].logical_turn_id, initial_id)

    async def test_no_time_reset_and_new_input_stop_old_wait(self) -> None:
        self.event.set_extra("maibot_followup_logical_turn_id", "turn-1")
        self.event.set_extra("maibot_reply_call_id", "reply-1")
        self.engine._run_planner_loop = AsyncMock(return_value={SHOULD_REPLY: False})
        await self.runtime.continue_after_reply(self.event, "cid", "1", 0, "wait", None)
        await self.runtime.continue_after_reply(self.event, "other", "1", 0, "continue", None)
        await self.runtime.continue_after_reply(self.event, "cid", "missing", 0, "wait", 0)
        task = asyncio.create_task(self.runtime.continue_after_reply(self.event, "cid", "1", 0, "wait", 30))
        self.runtime.followup_task = task
        await asyncio.sleep(0)
        self.assertEqual(self.runtime._agent_state, "wait")
        self.assertTrue(self.runtime._pending_wait_after_reply)
        self.assertEqual(self.runtime._pending_wait_tool_call_id, "reply-1")
        self.assertEqual(self.runtime._pending_wait_logical_turn_id, "turn-1")
        self.runtime.next_sequence()
        self.assertFalse(self.runtime._pending_wait_after_reply)
        self.assertIsNone(self.runtime._pending_wait_tool_call_id)
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.engine._run_planner_loop.assert_not_awaited()
        await self.runtime.continue_after_reply(self.event, "cid", "1", 1, "wait", 0)
        self.engine._run_planner_loop.assert_awaited_once()

    async def test_new_input_cancels_standalone_wait_inside_followup_without_losing_leader(self) -> None:
        self.event.set_extra("maibot_followup_logical_turn_id", "turn-1")
        self.event.set_extra("maibot_reply_call_id", "reply-1")
        started = asyncio.Event()

        async def replan(*args):
            started.set()
            await self.runtime.wait_for_wake(30, tool_call_id="w", logical_turn_id="followup")

        self.engine._run_planner_loop = AsyncMock(side_effect=replan)
        task = asyncio.create_task(self.runtime.continue_after_reply(self.event, "cid", "1", 0, "wait", 0))
        self.runtime.followup_task = task
        await asyncio.wait_for(started.wait(), 2)
        self.assertEqual(self.runtime._consecutive_wait_count, 2)
        self.runtime.next_sequence()
        self.assertFalse(self.runtime.is_locked())
        self.runtime._enter_running_state()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertEqual(self.runtime._agent_state, "running")
        self.assertEqual(self.runtime._consecutive_wait_count, 0)
        self.assertIsNone(self.runtime._pending_wait_tool_call_id)

    async def test_error_or_cancel_never_starts_a_new_turn(self) -> None:
        entry = {"message_id": "1", "text": "问题", "sender_id": "A", "sender": "甲", "components": []}
        self.runtime.prepare_reply(self.event, {"after_reply": "continue"}, entry, [entry], 0)
        self.plugin.handover.state_of(self.event)["cid"] = "cid"
        for reason in ("cancelled", "error"):
            await self.plugin.on_agent_done(self.event, SimpleNamespace(run_end_reason=reason), None)
        self.event.set_result(MessageEventResult(chain=[Plain("异常")], result_content_type=ResultContentType.LLM_RESULT))
        await self.plugin.on_after_message_sent(self.event)
        self.assertIsNone(self.runtime.followup_task)

    async def test_host_provider_error_is_silent_before_split_and_send(self) -> None:
        entry = {"message_id": "1", "text": "问题"}
        decision = {REPLY_PICS: ["one"], REPLY_MENTIONS: [("42", "甲")], "after_reply": "continue"}
        self.runtime.prepare_reply(self.event, decision, entry, [entry], 0)
        detail = "All chat models failed: APIConnectionError: Connection error."
        await self.plugin.on_agent_done(self.event, SimpleNamespace(run_end_reason="error"), LLMResponse("err", detail))
        failed = TurnResult(status=TurnStatus.FAILED, error=RuntimeErrorInfo(code="provider_error", message=detail))
        turn = MagicMock()
        turn.input.event = self.event
        turn.events.return_value.__aiter__.return_value = [SimpleNamespace(payload=TurnFinished(result=failed))]
        chains = [chain async for chain in present_turn(turn, streaming=False)]
        self.assertEqual(len(chains), 1)
        self.assertIn(detail, chains[0].chain[0].text)
        self.event.set_result(MessageEventResult(chain=chains[0].chain, result_content_type=ResultContentType.LLM_RESULT))
        send = self.enterContext(patch.object(self.event, "send", new=AsyncMock()))
        split = self.enterContext(patch.object(self.plugin, "_split_reply"))
        self.enterContext(patch.object(global_config.response_post_process, "enable_response_post_process", True))
        await self.plugin.on_feature_decorating_result(self.event)
        await self.plugin.on_split_reply(self.event)
        await self.plugin.on_decorating_result(self.event)
        stage = RespondStage()
        stage.platform_settings = {}
        stage.enable_seg = False
        with patch("astrbot.core.pipeline.respond.stage.call_event_hook") as hook:
            await stage.process(self.event)
            hook.assert_not_awaited()
        split.assert_not_awaited()
        send.assert_not_awaited()
        self.assertFalse(self.event.get_extra("planner_reply_media"))
        self.assertFalse(self.event.get_extra("planner_reply_recorded"))
        self.assertIsNone(self.runtime.followup_task)

    async def test_error_filter_uses_handover_and_status_not_message_text(self) -> None:
        text = "LLM 响应错误: All chat models failed: APIConnectionError: Connection error."
        self.event.set_result(MessageEventResult(
            chain=[Plain(text)], result_content_type=ResultContentType.AGENT_RUNNER_ERROR,
        ))
        await self.plugin.on_feature_decorating_result(self.event)
        self.assertEqual(self.event.get_result().chain, [Plain(text)])
        entry = {"message_id": "1", "text": "这是什么意思"}
        self.runtime.prepare_reply(self.event, {}, entry, [entry], 0)
        await self.plugin.on_agent_done(
            self.event, SimpleNamespace(run_end_reason="completed"), LLMResponse("assistant", text),
        )
        self.event.set_result(MessageEventResult(chain=[Plain(text)], result_content_type=ResultContentType.LLM_RESULT))
        await self.plugin.on_feature_decorating_result(self.event)
        self.assertEqual(self.event.get_result().chain, [Plain(text)])
        self.event.set_result(MessageEventResult(
            chain=[Plain("自定义错误提示")], result_content_type=ResultContentType.AGENT_RUNNER_ERROR,
        ))
        await self.plugin.on_feature_decorating_result(self.event)
        self.assertFalse(self.event.get_result().chain)
        self.assertTrue(self.event.is_stopped())

    async def test_explicit_emoji_uses_verified_binding_and_counts_only_delivery(self) -> None:
        manager = self.plugin.emoji_manager
        digest = hashlib.sha256(b"selected").hexdigest()
        path = self.plugin.data_dir / "old.png"
        path.write_bytes(b"selected")
        manager.store.upsert_emoji(digest[:32], str(path), registered=True)
        target = {"message_id": "old", "sender_id": "42", "sender": "甲", "text": "[图片]",
                  "components": [], "image_hashes": [digest]}
        turn = PlannerTurn(plugin=self.plugin, session_id=CHAT, user_id="A", tool_specs=build_specs(False, False),
                           passive_replyer=False)
        turn.history_targets["old"] = target
        turn.set_batch([])
        args = {"msg_id": "old", "chat_anlyze": "回应表情", "attach_emoji": {"msg_id": "old"}}
        await self.engine._execute_tool_calls(turn, [("reply", args, "1")])
        decision = await self.engine._decision_of(turn)
        self.runtime.prepare_reply(self.event, decision, target, [target], 0)
        await self.plugin.on_feature_llm_request(self.event, ProviderRequest(contexts=[]))
        self.event.set_result(MessageEventResult(chain=[Plain("回应")], result_content_type=ResultContentType.LLM_RESULT))
        self.plugin.handover.apply_attachments(self.event, self.plugin.handover.state_of(self.event))
        self.assertEqual(self.event.get_result().chain, [Plain("回应")])
        self.assertEqual(manager.store.get_emoji(digest[:32])["use_count"], 0)
        self.enterContext(patch.object(global_config.response_post_process, "typing_speed", 0))
        send = self.enterContext(patch.object(self.event, "send", new=AsyncMock()))
        write = self.enterContext(patch.object(self.plugin, "_write_sent_image_blocks", new=AsyncMock()))
        await self.plugin.on_split_reply_sent(self.event)
        await self.plugin.on_split_reply_sent(self.event)
        send.assert_awaited_once()
        self.assertEqual(send.await_args.args[0].chain, [Image.fromFileSystem(path)])
        write.assert_awaited_once_with(self.event, [Image.fromFileSystem(path)])
        self.assertEqual(manager.store.get_emoji(digest[:32])["use_count"], 1)
        path.write_bytes(b"other")
        outcome = await turn.runtime.execute("reply", args, "2")
        self.assertIn("回复已安排", outcome["content"])
        self.assertIn("不一致", turn.reply["notes"][-1])
        decision = await self.engine._decision_of(turn)
        self.assertFalse(decision[REPLY_EMOJI])

    async def test_passive_planner_supplement_sends_ordered_media_and_mentions(self) -> None:
        self.enterContext(patch.object(global_config.experimental, "passive_replyer", True))
        self.enterContext(patch.object(global_config.chat, "enable_reply_at", True))
        self.enterContext(patch.object(global_config.chat.reply_style, "group_quote_frequency", "never"))
        self.enterContext(patch.object(global_config.response_post_process, "typing_speed", 0))
        self.enterContext(patch.object(global_config.response_splitter, "splitter_interval", 0))
        self.enterContext(patch.object(global_config.response_splitter, "mode", "rule"))
        self.enterContext(patch.object(global_config.response_post_process, "enable_response_post_process", True))
        self.enterContext(patch.object(global_config.response_splitter, "enable", True))
        self.enterContext(patch.object(self.engine, "steering", False))
        module = "maibot.src.maisaka.reasoning_engine."
        self.enterContext(patch(module + "get_instance_root", return_value=self.plugin.data_dir))
        self.enterContext(patch(module + "supports_modality", return_value=False))
        self.enterContext(patch.object(self.engine, "_host_tools", return_value={}))
        self.enterContext(patch.object(self.engine, "_build_planner_injected_user_messages", return_value=[]))
        self.enterContext(patch.object(self.engine.chat_loop_service, "_build_request_messages", return_value=("系统", [{"role": "user", "content": "问题"}])))
        self.enterContext(patch.object(self.engine.chat_loop_service, "_tail_user_messages", return_value=[]))
        manager = self.plugin.emoji_manager
        path = self.plugin.data_dir / "pending.png"
        path.write_bytes(b"pending")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        manager.store.upsert_emoji(digest[:32], str(path), registered=False)
        entry = {"message_id": "m", "sender_id": "42", "sender": "甲", "text": "看图", "unrecognized_images": [],
                 "image_hashes": ["", digest], "components": [Image(file="picture"), Image(file="sticker")]}
        plan = {"msg_id": "m", "parts": [
            {"type": "at", "msg_id": "m"}, {"type": "reply"}, {"type": "at", "msg_id": "m"},
            {"type": "emoji", "source": "m", "index": 1}, {"type": "pic", "source": "m", "index": 0},
        ]}
        provider = SimpleNamespace()
        self.enterContext(patch.object(self.engine, "_resolve_provider", return_value=provider))
        entry["forward_roots"] = [Node(name="甲", content=[Plain("转发中的图片说明")])]
        provider.text_chat = AsyncMock(side_effect=[
            LLMResponse("assistant", "", tools_call_name=["view_forward_message"],
                        tools_call_args=[{"msg_id": "m"}], tools_call_ids=["forward"]),
            LLMResponse("assistant", "复用表情并发图"),
            LLMResponse("assistant", json.dumps(plan)),
        ])
        request = self.enterContext(patch.object(self.engine, "_request_planner", wraps=self.engine._request_planner))
        decision = await self.engine._run_planner_loop(self.event, CHAT, [entry])
        self.assertTrue(decision[SHOULD_REPLY], decision[REASON])
        self.assertEqual(provider.text_chat.await_count, 3)
        params = provider.text_chat.await_args.kwargs
        self.assertIs(params["func_tool"], request.await_args.args[4])
        self.assertIn('"context_emojis": [{"source": "m", "indices": [1]}]', params["prompt"])
        self.assertIn("复用表情并发图", params["prompt"])
        self.assertNotIn(str(path), params["prompt"])
        self.runtime.prepare_reply(self.event, decision, entry, [entry], 0)
        state = self.plugin.handover.state_of(self.event)
        self.assertEqual(state["quote_target_id"], "m")
        req = ProviderRequest(contexts=[])
        await self.plugin.handover.inject(self.event, req, state)
        self.assertIn("上述附件由系统发送", str(req.extra_user_content_parts))
        self.assertIn("转发中的图片说明", str(req.extra_user_content_parts))
        self.event.set_result(MessageEventResult(chain=[Plain("第一段\n第二段")], result_content_type=ResultContentType.LLM_RESULT))
        await self.plugin.on_feature_decorating_result(self.event)
        await self.plugin.on_split_reply(self.event)
        await self.plugin.on_decorating_result(self.event)
        at = At(qq="42", name="甲")
        self.assertEqual(self.event.get_result().chain, [at, Plain(" "), Plain("第一段")])
        send = self.enterContext(patch.object(self.event, "send", new=AsyncMock(return_value=None)))
        self.enterContext(patch.object(self.plugin, "_write_sent_image_blocks", new=AsyncMock()))
        await self.plugin.on_split_reply_sent(self.event)
        await self.plugin.on_split_reply_sent(self.event)
        self.assertEqual([call.args[0].chain for call in send.await_args_list], [
            [Plain("第二段"), Plain(" "), at], [Image.fromFileSystem(path)], [Image(file="picture")],
        ])
        self.assertEqual(manager.store.get_emoji(digest[:32])["use_count"], 1)
        trace = PlannerTraceStore(self.plugin.data_dir).read_trace(self.event.get_extra("maibot_trace_id"))
        self.assertEqual(trace["rounds"][-1]["reply_supplement"], plan)

    async def test_supplement_retry_replays_original_image_prefix_and_validates_before_loading(self) -> None:
        turn = PlannerTurn(plugin=self.plugin, session_id=CHAT, user_id="A", tool_specs=[], passive_replyer=True)
        turn.set_batch([{"message_id": "m"}])
        image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,aW1hZ2U="}}
        prefix = [{"role": "user", "content": [image]}]
        provider = SimpleNamespace(text_chat=AsyncMock(side_effect=[
            LLMResponse("assistant", json.dumps({"msg_id": "m", "parts": [
                {"type": "reply"}, {"type": "emoji", "emotion": "开心"},
                {"type": "pic", "source": "unknown", "index": 0},
            ]})),
            LLMResponse("assistant", '{"msg_id":"m","parts":[{"type":"reply"}]}'),
        ]))
        load = self.enterContext(patch.object(turn.runtime.tool_ctx, "load_emoji_by_description", new=AsyncMock()))
        snapshot = ResponseRequest(provider, "系统", prefix)
        result = await generate_reply_supplement(snapshot, "解释这张图", turn, ToolSet())
        self.assertEqual(result.plan.msg_id, "m")
        load.assert_not_awaited()
        first, retry = provider.text_chat.await_args_list
        self.assertEqual(first.kwargs["contexts"], prefix)
        self.assertEqual(retry.kwargs["contexts"], [*prefix, {"role": "user", "content": first.kwargs["prompt"]}])
        self.assertIn("unknown", retry.kwargs["prompt"])
        self.assertEqual(snapshot.context_items, [])
        self.assertIsNot(first.kwargs["contexts"][0], retry.kwargs["contexts"][0])
        provider.text_chat.reset_mock()
        provider.text_chat.side_effect = ReqAbortException()
        with self.assertRaises(ReqAbortException):
            await generate_reply_supplement(snapshot, "取消", turn, ToolSet())
        provider.text_chat.assert_awaited_once()

    async def test_supplement_rejects_invented_resources_and_keeps_valid_media(self) -> None:
        turn = PlannerTurn(plugin=self.plugin, session_id=CHAT, user_id="A", tool_specs=[], passive_replyer=True)
        turn.set_batch([{"message_id": "m"}])
        turn.tool_media["tool_result:call:0"] = "base64://aW1hZ2U="
        resources = SupplementResources.capture(turn)
        body = {"type": "reply"}
        picture = {"type": "pic", "source": "tool_result:call:0", "index": 0}
        for parts in ([body, body], [{"type": "reply", "text": "伪造正文"}], [picture, body],
                      [body, {**picture, "index": 1}], [body, {**picture, "source": "file:///private"}],
                      [body, {"type": "emoji", "source": "m", "emotion": "开心"}]):
            with self.subTest(parts=parts), self.assertRaises(ValueError):
                plan = ReplySupplementPlan.model_validate({"msg_id": None, "parts": parts})
                await resolve_supplement(plan, resources, turn)
        plan = ReplySupplementPlan.model_validate({"msg_id": None, "parts": [
            body, {"type": "emoji", "emotion": "开心"}, {"type": "emoji", "source": "unknown"}, picture,
        ]})
        supplement = await resolve_supplement(plan, resources, turn)
        self.assertEqual(supplement.media, [("base64://aW1hZ2U=", None)])
        self.assertIn("跳过表情包", turn.notes[-2])
        self.assertIn("跳过表情包", turn.notes[-1])
        self.assertIn("unknown", turn.notes[-1])

    async def test_typo_skips_command_receipts_and_runner_errors(self) -> None:
        self.enterContext(patch.object(global_config.response_post_process, "enable_response_post_process", True))
        self.enterContext(patch.object(global_config.typo, "enabled", True))
        inject = self.enterContext(patch.object(self.plugin, "_inject_chinese_typos"))
        for kind in (ResultContentType.GENERAL_RESULT, ResultContentType.AGENT_RUNNER_ERROR):
            self.event.set_result(MessageEventResult(chain=[Plain("一举")], result_content_type=kind))
            await self.plugin.on_typo_decorating_result(self.event)
            inject.assert_not_awaited()
            self.assertIsNone(self.event.get_extra("planner_typo_corrections"))

    async def test_rule_typo_correction_does_not_revert_the_substitution(self) -> None:
        self.enterContext(patch.object(global_config.response_post_process, "enable_response_post_process", True))
        self.enterContext(patch.multiple(global_config.typo, enabled=True, mode="rule", correction_enabled=True,
                                         correction_quote_enabled=False, error_rate=1.0, word_replace_rate=0.0))
        generator = "maibot.src.plugins.built_in.chinese_typo.typo_generator.ChineseTypoGenerator"
        with patch(generator + "._get_similar_frequency_chars", return_value=["你"]), \
             patch(generator + "._calculate_replacement_probability", return_value=1.0):
            for probability in (0.0, 1.0):
                self.event.set_result(MessageEventResult(
                    chain=[Plain("拟")], result_content_type=ResultContentType.LLM_RESULT,
                ))
                with patch.object(global_config.typo, "correction_probability", probability):
                    await self.plugin.on_typo_decorating_result(self.event)
                self.assertEqual(self.event.get_result().chain[0].text, "你")
                expected = [{"index": 0, "word": "拟", "quote": False}] if probability else []
                self.assertEqual(self.event.get_extra("planner_typo_corrections"), expected)

    async def test_dictionary_draw_once_and_protect_across_segments(self) -> None:
        event = self.event
        self.enterContext(patch.multiple(global_config.typo, enabled=True, mode="dictionary",
                                         dictionary_probability=0.5, correction_enabled=True,
                                         correction_probability=1, correction_quote_enabled=False))
        self.enterContext(patch.object(global_config.response_post_process, "enable_response_post_process", True))
        event.set_result(MessageEventResult(
            chain=[Plain("一切"), Plain("一举")], result_content_type=ResultContentType.LLM_RESULT,
        ))
        event.set_extra("planner_split_rest", ["一切", "一举"])
        with patch("maibot.src.plugins.built_in.chinese_typo.dictionary_typo.random.random", return_value=0.7) as draw:
            await self.plugin.on_typo_decorating_result(event)
            draw.assert_called_once_with()
        self.assertEqual(event.get_extra("planner_typo_texts"), ["一切一举", "一切", "一举"])
        self.assertEqual(event.get_extra("planner_typo_corrections"), [])

        event.set_result(MessageEventResult(
            chain=[Plain("“"), Plain("一举")], result_content_type=ResultContentType.LLM_RESULT,
        ))
        event.set_extra("planner_split_rest", ["一切”", "一举"])
        with patch("maibot.src.plugins.built_in.chinese_typo.dictionary_typo.random.random", return_value=0.1):
            await self.plugin.on_typo_decorating_result(event)
        self.assertEqual(event.get_extra("planner_typo_texts"), ["“一举", "一切”", "已举"])
        self.assertEqual(event.get_extra("planner_split_rest"), ["一切”", "已举"])
        self.assertEqual(event.get_extra("planner_typo_corrections"), [{"index": 2, "word": "一举", "quote": False}])

    async def test_images_then_emoji_after_split_and_correction(self) -> None:
        self.enterContext(patch.object(global_config.response_post_process, "typing_speed", 0))
        self.enterContext(patch.object(global_config.response_splitter, "splitter_interval", 0))
        self.enterContext(patch.object(global_config.chat.reply_style, "group_quote_frequency", "never"))
        lookup = self.enterContext(patch("maibot.astrbot_compat.event.reply.find_sent_message_id", new=AsyncMock()))
        send = self.enterContext(patch.object(self.event, "send", new=AsyncMock()))
        recognize = self.enterContext(patch.object(self.plugin, "_recognize_sent_image", side_effect=["图一", "", "表情"]))
        append = self.enterContext(patch("maibot.astrbot_compat.event.reply.append_sent_image_blocks"))
        mark = self.enterContext(patch.object(self.plugin.emoji_manager, "update_emoji_usage_by_hash"))
        entry = {"message_id": "1", "text": "看看"}
        path = str(self.plugin.data_dir / "emoji.png")
        decision = {REPLY_PICS: ["one", "two"], REPLY_EMOJI: path, "emoji_hash": "selected",
                    REPLY_MENTIONS: [("42", "甲")]}
        self.runtime.prepare_reply(self.event, decision, entry, [entry], 0)
        self.event.set_result(MessageEventResult(
            chain=[Reply(id="1"), Plain("第一段")], result_content_type=ResultContentType.LLM_RESULT,
        ))
        self.event.set_extra("planner_split_rest", ["第二段"])
        self.event.set_extra("planner_typo_corrections", [{"index": 1, "word": "纠正", "quote": True}])
        await self.plugin.on_decorating_result(self.event)
        self.assertEqual(self.event.get_result().chain, [Reply(id="1"), At(qq="42", name="甲"), Plain(" "), Plain("第一段")])
        await self.plugin.on_split_reply_sent(self.event)
        await self.plugin.on_split_reply_sent(self.event)
        images = [Image(file="one"), Image(file="two"), Image.fromFileSystem(path)]
        self.assertEqual([call.args[0].chain for call in send.await_args_list],
                         [[Plain("第二段")], [Plain("纠正")], *[[image] for image in images]])
        self.assertEqual(len(self.plugin._image_tasks), 1)
        await asyncio.gather(*self.plugin._image_tasks)
        self.assertFalse(self.plugin._image_tasks)
        self.assertEqual([call.args[0] for call in recognize.await_args_list], images)
        append.assert_awaited_once_with(self.manager, CHAT, [
            {"type": "text", "text": "[图片]\n<image_content>图一</image_content>"},
            {"type": "text", "text": "[图片]"},
            {"type": "text", "text": "[图片]\n<image_content>表情</image_content>"},
        ])
        mark.assert_called_once_with("selected")
        lookup.assert_not_awaited()

    async def test_failed_send_stops_attachments_and_followup(self) -> None:
        self.enterContext(patch.object(global_config.response_post_process, "typing_speed", 0))
        send = self.enterContext(patch.object(self.event, "send", new=AsyncMock(side_effect=[None, OSError("断开")])))
        write = self.enterContext(patch.object(self.plugin, "_write_sent_image_blocks", new=AsyncMock()))
        mark = self.enterContext(patch.object(self.plugin.emoji_manager, "update_emoji_usage_by_hash"))
        entry = {"message_id": "1", "text": "看看"}
        decision = {REPLY_PICS: ["one", "two"], REPLY_EMOJI: "emoji.png", "emoji_hash": "selected", "after_reply": "continue"}
        self.runtime.prepare_reply(self.event, decision, entry, [entry], 0)
        state = self.plugin.handover.state_of(self.event)
        state["cid"] = "cid"
        self.event.set_result(MessageEventResult(chain=[Plain("正文")], result_content_type=ResultContentType.LLM_RESULT))
        await self.plugin.on_decorating_result(self.event)
        await self.plugin.on_split_reply_sent(self.event)
        await self.plugin.on_after_message_sent(self.event)
        await self.plugin.on_agent_done(self.event, SimpleNamespace(run_end_reason="completed"), object())
        await self.plugin.on_split_reply_sent(self.event)
        self.assertEqual(send.await_count, 2)
        self.assertEqual([item["success"] for item in self.event.get_extra("planner_send_results")], [True, True, False])
        head = self.event.get_extra("planner_head_message")
        self.assertEqual(head.processed_plain_text, "正文")
        snapshot = self.runtime._quote_counter.snapshot(head)
        self.assertEqual((snapshot.target_distance, snapshot.previous_burst), (1, 2))
        write.assert_any_await(self.event, [Image(file="one")])
        mark.assert_not_called()
        self.assertFalse(state.get("sent"))
        self.assertIsNone(self.runtime.followup_task)

    async def test_unregistered_context_emoji_but_not_banned_or_semantic(self) -> None:
        manager = self.plugin.emoji_manager
        digest = hashlib.sha256(b"pending").hexdigest()
        path = self.plugin.data_dir / "pending.png"
        path.write_bytes(b"pending")
        manager.store.upsert_emoji(digest[:32], str(path), registered=False)
        entry = {"message_id": "m", "text": "[图片]", "image_hashes": ["", digest]}
        turn = PlannerTurn(plugin=self.plugin, session_id=CHAT, user_id="A", tool_specs=build_specs(False, False), passive_replyer=False)
        turn.history_targets["m"] = entry
        turn.set_batch([])
        args = {"chat_anlyze": "回应", "attach_emoji": {"msg_id": "m", "index": 1}}
        await turn.runtime.execute("reply", args, "context")
        self.assertEqual(turn.reply["emoji_path"], str(path))
        self.assertEqual(turn.reply["emoji_hash"], digest[:32])
        self.assertFalse(manager.store.list_emojis(registered_only=True))
        manager.embed_model = "test"
        manager.embed = AsyncMock()
        manager.store.set_emoji_vector(digest[:32], "content", "test", np.array([1, 0]))
        await turn.runtime.execute("reply", {"chat_anlyze": "回应", "attach_emoji": {"content": "猫"}}, "semantic")
        self.assertFalse(turn.reply["emoji_path"])
        manager.embed.assert_not_awaited()
        manager.store.set_emoji_maintenance(digest[:32], banned=True)
        await turn.runtime.execute("reply", args, "banned")
        self.assertFalse(turn.reply["emoji_path"])
        self.assertIn("已禁用", turn.reply["notes"][-1])
        manager.store.delete_emoji(digest[:32])
        with patch("maibot.src.chat.image_system.image_manager.ImageManager._get_image_record",
                   return_value=SimpleNamespace(full_path=path)):
            await turn.runtime.execute("reply", args, "cache")
            self.assertEqual(turn.reply["emoji_path"], str(path))
            self.assertFalse(turn.reply["emoji_hash"])
            path.write_bytes(b"other")
            await turn.runtime.execute("reply", args, "mismatch")
            self.assertFalse(turn.reply["emoji_path"])
        self.assertFalse(manager.store.list_emojis())

    async def test_omitted_emoji_does_not_pick_or_send(self) -> None:
        send = self.enterContext(patch.object(self.event, "send", new=AsyncMock()))
        entry = {"message_id": "1", "text": "回应", "sender_id": "42", "sender": "甲", "components": []}
        self.runtime.prepare_reply(self.event, {}, entry, [entry], 0)
        await self.plugin.on_feature_llm_request(self.event, ProviderRequest(contexts=[]))
        self.event.set_result(MessageEventResult(chain=[Plain("正文")], result_content_type=ResultContentType.LLM_RESULT))
        await self.plugin.on_feature_decorating_result(self.event)
        await self.plugin.on_decorating_result(self.event)
        await self.plugin.on_split_reply_sent(self.event)
        send.assert_not_awaited()
        self.assertEqual(self.event.get_extra("planner_send_results")[0]["message_id"], "")
        self.assertNotIn("send_probability", vars(global_config.emoji))

    async def test_host_rendered_body_keeps_separate_emoji(self) -> None:
        self.enterContext(patch.object(global_config.response_post_process, "typing_speed", 0))
        send = self.enterContext(patch.object(self.event, "send", new=AsyncMock()))
        self.enterContext(patch.object(self.plugin, "_write_sent_image_blocks", new=AsyncMock()))
        mark = self.enterContext(patch.object(self.plugin.emoji_manager, "update_emoji_usage_by_hash"))
        entry = {"message_id": "1", "text": "看看"}
        self.runtime.prepare_reply(self.event, {REPLY_EMOJI: "emoji.png", "emoji_hash": "one"}, entry, [entry], 0)
        result = MessageEventResult(chain=[Plain("正文")], result_content_type=ResultContentType.LLM_RESULT)
        self.event.set_result(result)
        await self.plugin.on_feature_decorating_result(self.event)
        await self.plugin.on_decorating_result(self.event)
        result.chain = [Image.fromBytes(b"rendered body")]
        await self.plugin.on_split_reply_sent(self.event)
        send.assert_awaited_once()
        self.assertEqual(send.await_args.args[0].chain, [Image.fromFileSystem("emoji.png")])
        mark.assert_called_once_with("one")

    async def test_host_respond_does_not_reuse_failed_reply_attachments(self) -> None:
        self.enterContext(patch.object(global_config.response_post_process, "typing_speed", 0))
        self.enterContext(patch.object(global_config.response_post_process, "enable_response_post_process", True))
        send = self.enterContext(patch.object(self.event, "send", new=AsyncMock(side_effect=[OSError("断开"), None, None, None])))
        self.enterContext(patch.object(self.plugin, "_write_sent_image_blocks", new=AsyncMock()))
        mark = self.enterContext(patch.object(self.plugin.emoji_manager, "update_emoji_usage_by_hash"))
        stage = RespondStage()
        stage.platform_settings = {}
        stage.enable_seg = False
        path = str(self.plugin.data_dir / "emoji.png")

        async def after_sent(event, kind):
            await self.plugin.on_split_reply_sent(event)
            await self.plugin.on_after_message_sent(event)

        with patch("astrbot.core.pipeline.respond.stage.call_event_hook", side_effect=after_sent) as hook:
            for text in ("失败", "下一条", "成功"):
                entry = {"message_id": "1", "text": "回应", "sender_id": "42", "sender": "甲", "components": []}
                decision = {REPLY_EMOJI: path, "emoji_hash": text} if text != "下一条" else {}
                self.runtime.prepare_reply(self.event, decision, entry, [entry], 0)
                self.event.set_result(MessageEventResult(chain=[Plain(text)], result_content_type=ResultContentType.LLM_RESULT))
                await self.plugin.on_feature_decorating_result(self.event)
                await self.plugin.on_decorating_result(self.event)
                await stage.process(self.event)
                if text == "失败":
                    hook.assert_not_awaited()
            self.assertEqual(hook.await_count, 2)
        self.assertEqual([call.args[0].chain for call in send.await_args_list],
                         [[Plain("失败")], [Plain("下一条")], [Plain("成功")], [Image.fromFileSystem(path)]])
        mark.assert_called_once_with("成功")

    async def test_onebot_receipts_group_private_and_correction(self) -> None:
        self.enterContext(patch.object(global_config.response_post_process, "typing_speed", 0))
        self.enterContext(patch.object(global_config.chat.reply_style, "group_quote_frequency", "often"))
        self.enterContext(patch.object(global_config.chat.reply_style, "private_quote_frequency", "often"))
        self.enterContext(patch("astrbot.core.platform.astr_message_event.AstrMessageEvent.send", new=AsyncMock()))
        self.enterContext(patch.object(self.plugin, "_write_sent_image_blocks", new=AsyncMock()))
        history = self.enterContext(patch("maibot.astrbot_compat.event.reply.find_sent_message_id", new=AsyncMock()))
        store = PlannerTraceStore(self.plugin.data_dir)
        path = self.plugin.data_dir / "sticker.png"
        path.write_bytes(b"sticker")
        stage = RespondStage()
        stage.platform_settings = {}
        stage.enable_seg = False

        async def after_sent(event, kind):
            await self.plugin.on_split_reply_sent(event)
            await self.plugin.on_after_message_sent(event)

        self.enterContext(patch("astrbot.core.pipeline.respond.stage.call_event_hook", side_effect=after_sent))
        for group in (True, False):
            with self.subTest(group=group):
                bot = MagicMock()
                send = AsyncMock(side_effect=[{"message_id": -123}, {"data": {"message_id": 456}}, {"message_id": 789}])
                if group:
                    bot.send_group_msg = send
                else:
                    bot.send_private_msg = send
                message = self.event.message_obj
                message.type = MessageType.GROUP_MESSAGE if group else MessageType.FRIEND_MESSAGE
                message.group = Group("1234") if group else None
                message.sender.user_id = "42"
                message.message_id = "incoming"
                event = AiocqhttpMessageEvent("问题", message, PlatformMetadata("aiocqhttp", "", "test"),
                                               "1234" if group else "42", bot)
                original = event.send_message
                trace = store.begin_trace(event.unified_msg_origin, "provider", "prompt", [], [])
                event.set_extra("maibot_trace_id", trace["trace_id"])
                entry = {"message_id": "incoming", "text": "问题"}
                self.plugin.runtime_of(event.unified_msg_origin).prepare_reply(event, {REPLY_EMOJI: str(path)}, entry, [entry], 0)
                event.set_result(MessageEventResult(chain=[Plain("正文")], result_content_type=ResultContentType.LLM_RESULT))
                await self.plugin.on_feature_decorating_result(event)
                event.set_extra("planner_typo_corrections", [{"index": 0, "word": "纠正", "quote": True}])
                await self.plugin.on_decorating_result(event)
                await stage.process(event)
                self.assertEqual(send.await_count, 3)
                self.assertEqual(send.await_args_list[1].kwargs["message"][0]["data"]["id"], "-123")
                self.assertEqual(event.send_message, original)
                self.assertIs(event.bot, bot)
                sent = store.read_trace(trace["trace_id"])["host_stages"][-1]
                self.assertEqual(sent["sent_message_ids"], ["-123", "456", "789"])
                self.assertEqual([r["index"] for r in sent["send_results"]], [0, 1, 2])
                self.assertTrue(sent["send_results"][1]["set_quote"])
                self.assertEqual(sent["send_results"][2]["segment"], "[Image]")
                history.assert_not_awaited()

    async def test_onebot_rejection_records_failed_head_without_sending_emoji(self) -> None:
        bot = MagicMock()
        bot.send_private_msg = AsyncMock(return_value={"status": "failed", "retcode": 100})
        message = self.event.message_obj
        message.sender.user_id = "42"
        message.type = MessageType.FRIEND_MESSAGE
        event = AiocqhttpMessageEvent("问题", message, PlatformMetadata("aiocqhttp", "", "test"), "42", bot)
        store = PlannerTraceStore(self.plugin.data_dir)
        trace = store.begin_trace(event.unified_msg_origin, "provider", "prompt", [], [])
        event.set_extra("maibot_trace_id", trace["trace_id"])
        entry = {"message_id": "1", "text": "问"}
        self.runtime.prepare_reply(event, {REPLY_EMOJI: "not-sent.png"}, entry, [entry], 0)
        event.set_result(MessageEventResult(chain=[Plain("正文")], result_content_type=ResultContentType.LLM_RESULT))
        await self.plugin.on_feature_decorating_result(event)
        await self.plugin.on_decorating_result(event)
        stage = RespondStage()
        stage.platform_settings = {}
        stage.enable_seg = False
        with patch("astrbot.core.pipeline.respond.stage.call_event_hook", new=AsyncMock()) as hook:
            await stage.process(event)
            hook.assert_not_awaited()
        bot.send_private_msg.assert_awaited_once()
        row = store.read_trace(trace["trace_id"])["host_stages"][-1]["send_results"][0]
        self.assertFalse(row["success"])
        self.assertEqual(row["message_id"], "")

    async def test_onebot_failed_picture_preserves_body_receipt(self) -> None:
        self.enterContext(patch.object(global_config.response_post_process, "typing_speed", 0))
        self.enterContext(patch("astrbot.core.platform.astr_message_event.AstrMessageEvent.send", new=AsyncMock()))
        bot = MagicMock()
        bot.send_private_msg = AsyncMock(side_effect=[{"message_id": 123}, {"status": "failed", "retcode": 100}])
        message = self.event.message_obj
        message.sender.user_id = "42"
        message.type = MessageType.FRIEND_MESSAGE
        event = AiocqhttpMessageEvent("问题", message, PlatformMetadata("aiocqhttp", "", "test"), "42", bot)
        store = PlannerTraceStore(self.plugin.data_dir)
        trace = store.begin_trace(event.unified_msg_origin, "provider", "prompt", [], [])
        event.set_extra("maibot_trace_id", trace["trace_id"])
        entry = {"message_id": "1", "text": "问"}
        decision = {REPLY_PICS: ["base64://aW1hZ2U="], REPLY_EMOJI: "not-sent.png", "emoji_hash": "old"}
        self.runtime.prepare_reply(event, decision, entry, [entry], 0)
        event.set_result(MessageEventResult(chain=[Plain("正文")], result_content_type=ResultContentType.LLM_RESULT))
        await self.plugin.on_feature_decorating_result(event)
        await self.plugin.on_decorating_result(event)
        with patch.object(self.plugin.emoji_manager, "update_emoji_usage_by_hash") as mark:
            await event.send(event.get_result())
            await self.plugin.on_split_reply_sent(event)
            await self.plugin.on_after_message_sent(event)
            mark.assert_not_called()
        self.assertEqual(bot.send_private_msg.await_count, 2)
        stage = store.read_trace(trace["trace_id"])["host_stages"][-1]
        self.assertEqual(stage["sent_message_ids"], ["123"])
        self.assertEqual([r["success"] for r in stage["send_results"]], [True, False])
        self.assertFalse(self.plugin.handover.state_of(event).get("sent"))

    async def test_semantic_emoji_uses_only_requested_axes(self) -> None:
        manager = self.plugin.emoji_manager
        manager.embed_model = "test"
        manager.embed = AsyncMock(return_value=np.array([1, 0]))
        for name, emotion, content in (("cat", [0, 1], [1, 0]), ("dog", [1, 0], [0, 1])):
            digest = hashlib.sha256(name.encode()).hexdigest()[:32]
            path = self.plugin.data_dir / name
            path.write_bytes(name.encode())
            manager.store.upsert_emoji(digest, str(path), registered=True)
            manager.store.set_emoji_vector(digest, "emotion", "test", np.array(emotion))
            manager.store.set_emoji_vector(digest, "content", "test", np.array(content))
        turn = PlannerTurn(plugin=self.plugin, session_id=CHAT, user_id="A", tool_specs=build_specs(False, False), passive_replyer=False)
        for reference, expected in (({"content": "猫"}, "cat"), ("高兴", "dog")):
            await turn.runtime.execute("reply", {"chat_anlyze": "回复", "attach_emoji": reference}, expected)
            self.assertEqual(turn.reply["emoji_path"], str(self.plugin.data_dir / expected))
        self.assertEqual([call.args[0] for call in manager.embed.await_args_list], ["猫", "高兴"])
        manager.embed.side_effect = [np.array([0, 1]), np.array([1, 0])]
        await turn.runtime.execute("reply", {
            "chat_anlyze": "回复", "attach_emoji": {"emotion": "捂脸", "content": "猫"},
        }, "both")
        self.assertEqual(turn.reply["emoji_path"], str(self.plugin.data_dir / "cat"))

    async def test_explicit_zero_or_unavailable_emoji_keeps_body_without_auto_pick(self) -> None:
        entry = {"message_id": "1", "text": "聊聊", "sender_id": "42", "sender": "甲", "components": []}
        turn = PlannerTurn(plugin=self.plugin, session_id=CHAT, user_id="A", tool_specs=build_specs(False, False), passive_replyer=False)
        turn.set_batch([entry])
        for index, reference in enumerate((0, 1, {"msg_id": "missing"}, {"content": "未知"})):
            with self.subTest(reference=reference):
                await turn.runtime.execute("reply", {"chat_anlyze": "回复", "attach_emoji": reference}, str(index))
                decision = await self.engine._decision_of(turn)
                self.assertTrue(decision[SHOULD_REPLY])
                self.assertFalse(decision[REPLY_EMOJI])
                self.runtime.prepare_reply(self.event, decision, entry, [entry], 0)
                await self.plugin.on_feature_llm_request(self.event, ProviderRequest(contexts=[]))
                self.assertFalse(self.event.get_extra("planner_reply_media"))

    async def test_emoji_send_failure_never_counts_or_retries(self) -> None:
        self.enterContext(patch.object(global_config.response_post_process, "typing_speed", 0))
        send = self.enterContext(patch.object(self.event, "send", new=AsyncMock(side_effect=OSError("断开"))))
        write = self.enterContext(patch.object(self.plugin, "_write_sent_image_blocks", new=AsyncMock()))
        mark = self.enterContext(patch.object(self.plugin.emoji_manager, "update_emoji_usage_by_hash"))
        entry = {"message_id": "1", "text": "看看"}
        self.runtime.prepare_reply(self.event, {REPLY_EMOJI: "emoji.png", "emoji_hash": "one"}, entry, [entry], 0)
        self.event.set_result(MessageEventResult(chain=[Plain("正文")], result_content_type=ResultContentType.LLM_RESULT))
        await self.plugin.on_decorating_result(self.event)
        await self.plugin.on_split_reply_sent(self.event)
        await self.plugin.on_split_reply_sent(self.event)
        send.assert_awaited_once()
        write.assert_not_awaited()
        mark.assert_not_called()

    async def test_host_tail_only_on_final_text_segment(self) -> None:
        self.enterContext(patch.object(global_config.response_post_process, "enable_response_post_process", True))
        self.enterContext(patch.object(global_config.response_post_process, "typing_speed", 0))
        self.enterContext(patch.object(global_config.response_splitter, "splitter_interval", 0))
        self.enterContext(patch.object(global_config.response_splitter, "mode", "rule"))
        self.enterContext(patch.object(global_config.response_splitter, "enable", True))
        attachment = Image.fromBytes(b"test")
        self.event.set_result(MessageEventResult(
            chain=[Plain("第一段\n第二段\n第三段"), attachment], result_content_type=ResultContentType.LLM_RESULT,
        ))
        send = self.enterContext(patch.object(self.event, "send", new=AsyncMock()))
        write = self.enterContext(patch.object(self.plugin, "_write_sent_image_blocks", new=AsyncMock()))
        await self.plugin.on_split_reply(self.event)
        self.assertEqual([c.text for c in self.event.get_result().chain], ["第一段"])
        await self.plugin.on_split_reply_sent(self.event)
        await self.plugin.on_split_reply_sent(self.event)
        middle, last = [call.args[0].chain for call in send.await_args_list]
        self.assertEqual([c.text for c in middle], ["第二段"])
        self.assertEqual(last[0].text, "第三段")
        self.assertEqual(last[1:], [attachment])
        write.assert_awaited_once_with(self.event, [attachment])

    async def test_positive_delay_wakes_once(self) -> None:
        self.event.set_extra("maibot_followup_logical_turn_id", "turn-1")
        self.event.set_extra("maibot_reply_call_id", "reply-1")
        self.engine._run_planner_loop = AsyncMock(return_value={SHOULD_REPLY: False})
        started = asyncio.get_running_loop().time()
        await self.runtime.continue_after_reply(self.event, "cid", "1", 0, "wait", 1)
        self.assertGreaterEqual(asyncio.get_running_loop().time() - started, 0.99)
        self.engine._run_planner_loop.assert_awaited_once_with(self.event, CHAT, [])
        self.assertIn('"requested_seconds": 1', self.event.get_extra("maibot_followup_trigger"))
