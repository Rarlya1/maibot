"""插件的历史写入必须与宿主整个主会话 turn 互斥。"""

from astrbot.core.astr_agent_runtime.session import NativeAgentSession
from astrbot.core.conversation_mgr import ConversationConflictError, ConversationManager
from astrbot.core.db.sqlite import SQLiteDatabase
from astrbot.core.provider.entities import LLMResponse, TokenUsage
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, Mock, patch
import asyncio
import json

from maibot.astrbot_compat.adapters.compaction import ResponseRequest, project_chat_messages, project_messages
from maibot.astrbot_compat.core.history_compressor import maintain_history, trim_history
from maibot.astrbot_compat.core.tooling import planner_output_items
from maibot.astrbot_compat.utils.persist import (
    CONTEXT_SUMMARY_MARKER,
    replace_history,
    context_summary_text,
    append_sent_image_blocks,
    fill_content,
    mark_sent_reply_quote,
    save_entries,
)
from maibot.src.llm_models.exceptions import ReqAbortException
from maibot.src.llm_models.payload_content.tool_option import ToolCall
from maibot.src.maisaka.context.compaction import (
    COMPACTION_RETRY_INSTRUCTION,
    ContextSummaryMessage,
    PlannerRequestSnapshot,
    build_context_summary,
    message_text_for_compaction,
)
from maibot.src.maisaka.chat_loop_service import build_decision_context
from maibot.src.maisaka.context.planner_messages import build_planner_user_prefix_from_session_message
from maibot.src.maisaka.planner_action_judge import complete_missing_planner_action
from maibot.src.maisaka.runtime import ChatRuntime
from maibot.src.maisaka.tool_result_condenser import condense_tool_result, should_condense_tool_result
from maibot.astrbot_compat.utils import MERGED_ENTRIES, REPLY_MESSAGE_ID, SHOULD_REPLY


class ConversationWritesTest(IsolatedAsyncioTestCase):
    async def test_silent_message_waits_for_native_history_commit(self) -> None:
        session = SimpleNamespace(umo="qq:GroupMessage:1", is_main=True)
        conversation = SimpleNamespace(revision=None, history=[])
        manager = SimpleNamespace(
            get_curr_conversation_id=AsyncMock(return_value="cid"),
            get_conversation=AsyncMock(return_value=conversation),
            update_conversation=AsyncMock(),
        )
        blocks = [{"type": "text", "text": "观望消息"}]
        reply = {"role": "assistant", "content": "回复"}
        async with NativeAgentSession._execution_scope(session):
            pending = asyncio.create_task(save_entries(manager, session.umo, [{"blocks": blocks}]))
            await asyncio.sleep(0)
            manager.get_curr_conversation_id.assert_not_awaited()
            await asyncio.wait_for(save_entries(manager, "qq:GroupMessage:2", [{"blocks": blocks}]), 1)
            manager.update_conversation.assert_awaited_once()
            conversation.history = [reply]
        await asyncio.wait_for(pending, 1)
        manager.update_conversation.assert_awaited_with(
            session.umo, "cid", history=[reply, {"role": "user", "content": blocks}]
        )

    async def test_maintenance_waits_and_cancellation_releases_waiters(self) -> None:
        session = SimpleNamespace(umo="qq:GroupMessage:1", is_main=True)
        manager = SimpleNamespace(get_curr_conversation_id=AsyncMock(return_value=None))
        async with NativeAgentSession._execution_scope(session):
            tasks = [asyncio.create_task(operation) for operation in (
                replace_history(manager, session.umo, [], source=[], snapshot={}),
                append_sent_image_blocks(manager, session.umo, []),
                fill_content(manager, session.umo, "12", []),
                mark_sent_reply_quote(manager, session.umo, "12", "引用"),
            )]
            await asyncio.sleep(0)
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            self.assertTrue(all(task.cancelled() for task in tasks))
            manager.get_curr_conversation_id.assert_not_awaited()
        await asyncio.wait_for(mark_sent_reply_quote(manager, session.umo, "12", "引用"), 1)
        manager.get_curr_conversation_id.assert_awaited_once_with(session.umo)

    def test_summary_and_reset_use_real_message_window(self) -> None:
        summary = {"role": "user", "content": CONTEXT_SUMMARY_MARKER + "摘要"}
        history = [summary, *({"role": "user", "content": f"消息id：{i}"} for i in range(39))]
        self.assertEqual(trim_history(history, 40, 0), (history[1:], 0, ""))
        history.append({"role": "user", "content": "消息id：39"})
        kept, count, anchor = trim_history(history, 40, 0)
        self.assertEqual((len(kept), count, anchor), (8, 32, "31"))
        self.assertEqual(len(history), 41)
        self.assertIn(summary, history)
        fresh = [{"role": "user", "content": f"消息id：new{i}"} for i in range(35)]
        self.assertEqual(trim_history(fresh, 40, count, anchor), (fresh, 0, ""))

    async def test_silent_and_observing_save_and_merged_target_is_selectable(self) -> None:
        host = SimpleNamespace(handover=Mock(), decider=Mock())
        host.handover.state_of.return_value = {}
        runtime = ChatRuntime(host, "qq:GroupMessage:1")
        runtime._save = AsyncMock()
        event = Mock()
        items = [{"message_id": i, "unrecognized_images": []} for i in "ABC"]
        runtime.silent_reason = Mock(return_value="静默")
        self.assertFalse(await runtime.dispatch(event, items[:2]))
        runtime._save.assert_awaited_once_with(items[:2])
        runtime.silent_reason.return_value = ""
        host.decider.decide = AsyncMock(return_value={SHOULD_REPLY: False})
        self.assertFalse(await runtime.dispatch(event, items[:2]))
        self.assertEqual(runtime._save.await_count, 2)
        host.decider.decide.return_value = {
            SHOULD_REPLY: True, MERGED_ENTRIES: items[2:], REPLY_MESSAGE_ID: "C",
        }
        self.assertTrue(await runtime.dispatch(event, items[:2]))
        self.assertEqual(host.handover.prepare.call_args.args[1:3], (items[2], items))

    async def test_cold_restore_skips_host_tools_and_only_fills_half_once(self) -> None:
        module = "maibot.src.maisaka.chat_loop_service."
        history = [{"role": "user", "content": f"消息id：{i}"} for i in range(42)]
        for i in range(7):
            history.extend([
                {"role": "assistant", "tool_calls": [{"id": str(i)}]},
                {"role": "tool", "tool_call_id": str(i), "content": "旧网页" * 500},
            ])
        self.enterContext(patch("maibot.astrbot_compat.core.history_compressor.load_history", return_value=history))
        self.enterContext(patch(module + "planner_history", return_value={}))
        build = self.enterContext(patch("maibot.astrbot_compat.core.history_compressor.build_context_summary"))
        entry = {"message_id": "42", "text": "测一下"}
        messages, count, anchor = await build_decision_context(None, "A", "系统", "bot", 60, [entry], provider=Mock())
        self.assertEqual((len(messages[1:]), count, anchor), (32, 12, "11"))
        self.assertNotIn("旧网页", str(messages))
        self.assertEqual(len(history), 56)
        history.append({"role": "user", "content": "消息id：42"})
        kept, count, anchor = trim_history(history, 60, count, anchor)
        self.assertEqual((len(kept), count, anchor), (31, 12, "11"))
        self.assertEqual(len(trim_history(history, 61, None)[0]), 31)
        self.assertEqual(len(trim_history(history, 0, None)[0]), 43)
        build.assert_not_awaited()

    async def test_action_judge_uses_five_real_messages_and_only_declared_arguments(self) -> None:
        history = [{"role": "user", "content": str(i)} for i in range(6)]
        history.extend([
            {"role": "user", "content": CONTEXT_SUMMARY_MARKER + "摘要"},
            {"role": "assistant", "tool_calls": [{"id": "1"}], "content": "工具"},
            {"role": "tool", "content": "结果"},
            {"role": "user", "content": "通知", "is_notify": True},
        ])
        history.append({"role": "user", "content": "当前"})
        provider = SimpleNamespace(get_model=Mock(return_value="planner"), text_chat=AsyncMock(return_value=LLMResponse(
            "assistant", '{"action":"reply","session_id":"B"}', usage=TokenUsage(10, 2, 4),
        )))
        items = planner_output_items(LLMResponse("assistant", " 发言指导 ", id="round-1"))
        judgment = await complete_missing_planner_action(
            items, [{"name": "reply"}, {"name": "wait"}], provider=provider, logical_turn_id=None,
            session_id="A", chat_history=project_chat_messages(history, "A"),
        )
        payload = json.loads(provider.text_chat.await_args.kwargs["prompt"])
        self.assertEqual([m["text"] for m in payload["recent_chat"]], ["2", "3", "4", "5", "当前"])
        self.assertEqual(judgment.tool_call.meta.logical_turn_id, "round-1")
        call = judgment.tool_call.tool_call
        self.assertEqual(call.func_name, "reply")
        self.assertEqual(call.materialize_args(), {"chat_anlyze": "发言指导"})
        self.assertEqual(call.materialize_extra_content()["tool_call_source"], "action_judge")
        self.assertEqual(judgment.metadata["prompt_tokens"], 12)
        self.assertEqual(judgment.metadata["completion_tokens"], 4)

    async def test_action_judge_requires_text_without_calls_and_both_tools(self) -> None:
        provider = SimpleNamespace(text_chat=AsyncMock())
        tools = [{"name": "reply"}, {"name": "wait"}]
        for response, specs in (
            (LLMResponse("assistant"), tools),
            (LLMResponse("assistant", "  "), tools),
            (LLMResponse("assistant", "接话", tools_call_name=["wait"]), tools),
            (LLMResponse("assistant", "接话"), tools[1:]),
            (LLMResponse("assistant", "接话"), tools[:1]),
        ):
            self.assertIsNone(await complete_missing_planner_action(
                planner_output_items(response), specs, session_id="A", provider=provider, logical_turn_id=None,
            ))
        provider.text_chat.assert_not_awaited()
        provider.text_chat.return_value = LLMResponse("assistant", '{"action":"wait","seconds":45}')
        provider.get_model = Mock(return_value="planner")
        judgment = await complete_missing_planner_action(
            planner_output_items(LLMResponse("assistant", "等一下")), tools, session_id="A", provider=provider,
            logical_turn_id="override",
        )
        self.assertEqual(judgment.tool_call.meta.logical_turn_id, "override")
        self.assertEqual(judgment.tool_call.tool_call.func_name, "wait")
        self.assertEqual(judgment.tool_call.tool_call.materialize_args(), {})

    async def test_action_judge_restricts_routes_to_both_declarations(self) -> None:
        provider = SimpleNamespace(get_model=Mock(return_value="planner"), text_chat=AsyncMock())
        tools = [
            {"name": name, "parameters": {"type": "object", "properties": {"session_id": {"enum": ids}}}}
            for name, ids in (("reply", ["A", "B"]), ("wait", ["B", "C"]))
        ]
        history = project_chat_messages([{"role": "user", "content": [
            {"type": "text", "text": "你好"}, {"type": "text", "text": "消息id：1"},
        ]}], "B")
        items = planner_output_items(LLMResponse("assistant", "回应招呼"))
        provider.text_chat.return_value = LLMResponse("assistant", '{"action":"reply","session_id":"B"}')
        judgment = await complete_missing_planner_action(
            items, tools, session_id="A", logical_turn_id=None, provider=provider, chat_history=history,
        )
        payload = json.loads(provider.text_chat.await_args.kwargs["prompt"])
        self.assertEqual(payload["reply_sessions"], ["B"])
        self.assertEqual(payload["recent_chat"], [{"text": "你好", "session_id": "B"}])
        self.assertEqual(judgment.tool_call.tool_call.materialize_args(), {"session_id": "B", "chat_anlyze": "回应招呼"})
        provider.text_chat.return_value = LLMResponse("assistant", '{"action":"reply","session_id":"A"}')
        with self.assertRaisesRegex(ValueError, "无效选项"):
            await complete_missing_planner_action(items, tools, session_id="A", logical_turn_id=None, provider=provider)
        tools[0]["parameters"]["properties"]["session_id"]["enum"] = ["A"]
        with self.assertRaisesRegex(ValueError, "没有同时允许"):
            await complete_missing_planner_action(items, tools, session_id="A", logical_turn_id=None, provider=provider)
        self.assertEqual(provider.text_chat.await_count, 2)

    async def test_compaction_rejects_invalid_entries_and_omits_internal_reasoning(self) -> None:
        provider = SimpleNamespace(text_chat=AsyncMock(side_effect=[
            LLMResponse("assistant", '{"pending":[{"owner":"甲"}]}'),
            LLMResponse("assistant", '{"pending":[" 甲需确认 ","甲需确认",""]}'),
        ]))
        raw = [{"role": "reasoning", "content": "内部推理"}, {"role": "user", "content": "问题"}]
        projected = project_messages(raw, "A")
        summary = await build_context_summary(
            [message for group in projected.values() for message in group],
            planner_snapshot=PlannerRequestSnapshot(ResponseRequest(provider, "系统", []), ()),
            previous_summary=None, recent_messages=[], session_id="A",
        )
        first, retry = provider.text_chat.await_args_list
        self.assertNotIn("内部推理", first.kwargs["prompt"])
        self.assertIn("禁止调用任何工具", retry.kwargs["prompt"])
        self.assertEqual(summary.content, "未完事项:\n- 甲需确认")

    def test_compaction_uses_image_descriptions_without_encoding_binary(self) -> None:
        message = {"role": "user", "content": [
            {"type": "text", "text": "[图片]<image_content>游泳馆</image_content>" + "文" * 700},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,QUJDRA=="}},
            {"type": "text", "text": "<Quoted Message>\n原话\n消息id：7\n</Quoted Message>"},
            {"type": "text", "text": "<system_reminder>User ID: 11, Nickname: 甲</system_reminder>"},
            {"type": "text", "text": "消息id：8"},
        ]}
        projected, = project_messages([message], "A")[id(message)]
        record = json.loads(message_text_for_compaction(projected))
        self.assertEqual(record["message_id"], "8")
        self.assertEqual(record["session_id"], "A")
        self.assertEqual(record["speaker"], "甲")
        self.assertEqual(record["quotes"], ["7"])
        self.assertIn('quote="7"', build_planner_user_prefix_from_session_message(projected.original_message))
        self.assertIn("游泳馆", record["content"])
        self.assertNotIn("base64", str(record))
        self.assertIn("文" * 700, record["content"])
        self.assertIsNone(record["time"])
        self.assertIn("base64", str(message))

    async def test_compaction_preserves_failed_results_and_deduplicates_covered_messages(self) -> None:
        call = {"role": "assistant", "content": "内部分析", "tool_calls": [
            {"id": "1", "function": {"name": "query", "arguments": '{"city":"上海"}'}},
            {"id": "2", "function": {"name": "send", "arguments": json.dumps({"body": "x" * 800})}},
        ]}
        reply = {"role": "tool", "tool_call_id": "2", "tool_name": "send", "success": False, "content": "未发出" * 500}
        recent = {"role": "user", "content": "仍然保留"}
        provider = SimpleNamespace(text_chat=AsyncMock(side_effect=[
            LLMResponse("assistant", "{}", tools_call_name=["send"]),
            LLMResponse("assistant", '{"pending":["重新确认"]}'),
        ]))
        projected = project_messages([call, reply, recent], "A")
        previous = ContextSummaryMessage(content="此前进展", timestamp=None)
        still_visible, = projected[id(recent)]
        request = ResponseRequest(provider, "系统", [
            {"role": "user", "content": previous.processed_plain_text}, recent,
        ])
        await build_context_summary(
            [*projected[id(call)], *projected[id(reply)] * 2, still_visible],
            planner_snapshot=PlannerRequestSnapshot(request, (previous, still_visible)),
            previous_summary=previous, recent_messages=[still_visible], session_id="A",
        )
        self.assertEqual(request.context_items, [])
        first, retry = [request.kwargs for request in provider.text_chat.await_args_list]
        data, _, instruction = first["prompt"].partition("</additional_conversation_data>")
        records = [json.loads(line) for line in data.splitlines()[1:]]
        self.assertEqual([item["call_id"] for item in records], ["1", "2", "2"])
        self.assertEqual(records[0]["args"], {"city": "上海"})
        self.assertEqual(records[2]["tool"], "send")
        self.assertFalse(records[2]["success"])
        self.assertIn("未发出", records[2]["content"])
        self.assertNotIn("内部分析", data)
        self.assertIn('"topics":[]', instruction)
        self.assertNotIn("仍然保留", first["prompt"])
        self.assertIn("此前进展", first["contexts"][0]["content"])
        self.assertIn("仍然保留", first["contexts"][1]["content"])
        self.assertEqual(retry["contexts"], [*first["contexts"], {"role": "user", "content": first["prompt"]}])
        self.assertEqual(retry["prompt"], COMPACTION_RETRY_INSTRUCTION)
        self.assertTrue(all(item["role"] == "user" for item in retry["contexts"]))

    async def test_summary_includes_runtime_pairs_and_retries_without_tool_call(self) -> None:
        module = "maibot.src.maisaka.chat_loop_service."
        history = [{"role": "user", "content": f"消息id：{i}"} for i in range(10)]
        self.enterContext(patch("maibot.astrbot_compat.core.history_compressor.load_history", return_value=history))
        self.enterContext(patch(module + "planner_history", return_value={}))
        append = self.enterContext(patch("maibot.astrbot_compat.core.history_compressor.replace_history", return_value=[]))
        tools = {mid: [
            {"role": "assistant", "tool_calls": [{"id": mid, "function": {"name": "query", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": mid, "content": "结果" + mid},
        ] for mid in ("4", "5")}
        provider = SimpleNamespace(text_chat=AsyncMock(side_effect=[
            LLMResponse("assistant", '{"progress":["无效"]}', tools_call_name=["wait"]),
            LLMResponse("assistant", '```json\n{"progress":["完成"]}\n```'),
        ]))
        runtime = SimpleNamespace(planner_request_snapshot=ResponseRequest(
            provider, "系统", [{"role": "user", "content": "结果5"}], tool_call_ids={"5"},
        ))
        messages, count, anchor = await build_decision_context(
            None, "A", "系统", "bot", 10, [], 0, provider=provider, tool_history=tools, runtime=runtime,
        )
        first, retry = provider.text_chat.await_args_list
        prompt = first.kwargs["prompt"]
        self.assertTrue(prompt.startswith("<additional_conversation_data>\n"))
        self.assertIn("结果4", prompt)
        self.assertNotIn("结果5", prompt)
        self.assertIn("结果5", first.kwargs["contexts"][0]["content"])
        self.assertEqual(retry.kwargs["contexts"], [*first.kwargs["contexts"], {"role": "user", "content": prompt}])
        self.assertIn("禁止调用任何工具", retry.kwargs["prompt"])
        self.assertEqual((count, anchor, list(tools)), (0, "", ["5"]))
        self.assertIsNone(runtime.planner_request_snapshot)
        self.assertNotIn("结果4", str(messages))
        self.assertEqual([m["role"] for m in messages[2:5]], ["user", "assistant", "tool"])
        self.assertIn("完成", context_summary_text(append.await_args.args[2][0]))

    async def test_large_completed_turn_compacts_once_before_next_request(self) -> None:
        module = "maibot.src.maisaka.chat_loop_service."
        self.enterContext(patch(module + "planner_history", return_value={}))
        history = [{"role": "user", "content": f"消息id：{i}"} for i in range(31)]
        history.append({"role": "assistant", "content": "已发送的结果"})
        conversation = SimpleNamespace(revision=None, history=history)
        manager = SimpleNamespace(
            get_curr_conversation_id=AsyncMock(return_value="cid"),
            get_conversation=AsyncMock(return_value=conversation), update_conversation=AsyncMock(),
        )
        exchange = []
        for index in range(16):
            ids = [str(index), "extra"] if index == 0 else [str(index)]
            exchange.append({"role": "assistant", "tool_calls": [
                {"id": call_id, "function": {"name": "query", "arguments": "{}"}} for call_id in ids
            ]})
            exchange.extend({"role": "tool", "tool_call_id": call_id, "content": "旧网页"} for call_id in ids)
        tools = {"30": exchange}
        provider = SimpleNamespace(text_chat=AsyncMock(return_value=LLMResponse("assistant", '{"progress":["已查完"]}')))
        messages, count, anchor = await build_decision_context(
            manager, "A", "系统", "bot", 60, [{"message_id": "32"}], 0, provider=provider, tool_history=tools,
            runtime=SimpleNamespace(planner_request_snapshot=ResponseRequest(provider, "系统", [], cid="cid")),
        )
        self.assertEqual((count, anchor, tools), (0, "", {}))
        self.assertEqual(len(messages[1:]), 15)
        self.assertIn("已查完", str(messages))
        self.assertIn("已发送的结果", str(messages))
        self.assertNotIn("旧网页", str(messages))
        self.assertIn("旧网页", provider.text_chat.await_args.kwargs["prompt"])
        conversation.history = manager.update_conversation.await_args.kwargs["history"]
        self.assertEqual(len(conversation.history), 13)
        for i in range(32, 42, 2):
            conversation.history.extend([{"role": "user", "content": f"消息id：{i}"},
                                         {"role": "assistant", "content": "新回复"}])
            tools[str(i)] = exchange[-2:]
            messages, count, anchor = await build_decision_context(
                manager, "A", "系统", "bot", 60, [{"message_id": str(i + 2)}], count, anchor,
                provider=provider, tool_history=tools,
            )
        self.assertEqual((count, anchor, len(messages[1:])), (0, "", 35))
        provider.text_chat.assert_awaited_once()
        manager.update_conversation.assert_awaited_once()

    async def test_tool_only_overflow_preserves_real_messages_and_commits_after_summary(self) -> None:
        module = "maibot.src.maisaka.chat_loop_service."
        history = [{"role": "user", "content": f"消息id：{i}"} for i in range(4)]
        exchange = [{"role": "assistant", "tool_calls": [{"id": "a", "function": {"name": "query", "arguments": "{}"}}]},
                    {"role": "tool", "tool_call_id": "a", "content": "回执"}]
        tools = {"1": exchange * 3, "3": exchange}
        self.enterContext(patch("maibot.astrbot_compat.core.history_compressor.load_history", return_value=history))
        self.enterContext(patch(module + "planner_history", return_value={}))
        provider = Mock()
        request = ResponseRequest(provider, "系统", [])
        runtime = SimpleNamespace(planner_request_snapshot=request)
        build = self.enterContext(patch("maibot.astrbot_compat.core.history_compressor.build_context_summary",
                                        return_value=ContextSummaryMessage(content="已查询", timestamp=None)))
        append = self.enterContext(patch("maibot.astrbot_compat.core.history_compressor.replace_history", side_effect=RuntimeError("写入失败")))
        for limit in (0, 13):
            messages, _, _ = await build_decision_context(
                None, "A", "系统", "bot", limit, [], 0, provider=Mock(), tool_history=tools,
            )
            self.assertEqual(len(messages), 14)
        build.assert_not_awaited()
        with self.assertRaisesRegex(RuntimeError, "写入失败"):
            await build_decision_context(None, "A", "系统", "bot", 12, [], 0, provider=provider, tool_history=tools, runtime=runtime)
        self.assertEqual(list(tools), ["1", "3"])
        self.assertIs(runtime.planner_request_snapshot, request)
        append.side_effect = None
        append.return_value = []
        messages, count, anchor = await build_decision_context(
            None, "A", "系统", "bot", 12, [], 0, provider=provider, tool_history=tools, runtime=runtime,
        )
        self.assertEqual((count, anchor, list(tools)), (0, "", ["3"]))
        self.assertEqual([m["role"] for m in messages[-3:]], ["assistant", "tool", "user"])
        self.assertEqual(len(build.await_args.args[0]), 6)
        self.assertIsNone(runtime.planner_request_snapshot)

    async def test_tool_condense_error_preserves_raw_result(self) -> None:
        provider = SimpleNamespace(text_chat=AsyncMock(side_effect=ValueError("400")))
        call = ToolCall(call_id="c", func_name="query", args={"id": "猫"})
        result = await condense_tool_result(provider, call, "完整原文", "查询", session_id="A")
        self.assertEqual(result, "完整原文")
        request = provider.text_chat.await_args.kwargs
        self.assertEqual(request["contexts"], [])
        self.assertIn('[工具结果整理任务]\n工具名称：query\n调用参数：{"id": "猫"}', request["prompt"])
        provider.text_chat.side_effect = ReqAbortException()
        with self.assertRaises(ReqAbortException):
            await condense_tool_result(provider, call, "完整原文", "", session_id="A")
        for tool_name in ("subagent", "subagent_status", "subagent_stop"):
            self.assertFalse(should_condense_tool_result(tool_name, "长" * 20000, success=True))

    async def test_failed_summary_keeps_previous_summary_and_rebases_after_reset(self) -> None:
        module = "maibot.src.maisaka.chat_loop_service."
        self.enterContext(patch(module + "planner_history", return_value={}))
        summary = {"role": "user", "content": CONTEXT_SUMMARY_MARKER + "旧摘要"}
        items = [{"role": "user", "content": [
            {"type": "text", "text": CONTEXT_SUMMARY_MARKER + "用户正文"},
            {"type": "text", "text": f"消息id：新{i}"},
        ]} for i in range(10)]
        self.assertIsNone(context_summary_text(items[0]))
        history = [summary, *items]
        manager = SimpleNamespace(
            get_curr_conversation_id=AsyncMock(return_value="cid"),
            get_conversation=AsyncMock(return_value=SimpleNamespace(revision=None, history=history)),
            update_conversation=AsyncMock(),
        )
        provider = SimpleNamespace(text_chat=AsyncMock(return_value=LLMResponse("assistant", "{}")))
        with self.assertLogs("astrbot.plugin.maibot", level="ERROR"):
            messages, count, anchor = await build_decision_context(
                manager, "A", "system", "bot", 10, [], 5, "旧4", provider=provider,
                runtime=SimpleNamespace(planner_request_snapshot=ResponseRequest(provider, "system", [], cid="cid")),
            )
        self.assertEqual((count, anchor), (0, ""))
        self.assertIn("旧摘要", str(messages))
        self.assertNotIn("新0", str(messages))
        manager.get_conversation.return_value.history = manager.update_conversation.await_args.kwargs["history"]
        self.assertEqual(len(manager.get_conversation.return_value.history), 6)
        messages, count, anchor = await build_decision_context(
            manager, "A", "system", "bot", 10, [], count, anchor, provider=provider,
        )
        self.assertEqual((count, anchor), (0, ""))
        self.assertEqual(provider.text_chat.await_count, 2)
        self.assertEqual(len(history), 11)

    async def test_full_window_defers_commit_until_a_current_planner_snapshot_exists(self) -> None:
        history = [{"role": "user", "content": f"消息id：{i}"} for i in range(10)]
        manager = SimpleNamespace(
            get_curr_conversation_id=AsyncMock(return_value="cid"),
            get_conversation=AsyncMock(return_value=SimpleNamespace(revision=None, history=history)),
            update_conversation=AsyncMock(),
        )
        provider = SimpleNamespace(text_chat=AsyncMock(return_value=LLMResponse("assistant", '{"topics":["新摘要"]}')))
        tools = {"1": [{"role": "tool", "tool_call_id": "same", "content": "未压缩的回执"}]}
        for request in (
            None,
            ResponseRequest(provider, "旧会话", [], cid="old"),
            ResponseRequest(provider, "重置前", [], cid="cid", source=[{"role": "user", "content": "旧历史"}]),
            ResponseRequest(Mock(), "其他模型", [], cid="cid"),
        ):
            runtime = SimpleNamespace(planner_request_snapshot=request)
            kept, _, _, _, _ = await maintain_history(
                manager, "A", 10, [], trimmed_count=0, trimmed_anchor="", tool_history=tools,
                provider=provider, runtime=runtime,
            )
            self.assertEqual(kept, history[-5:])
            self.assertIsNone(runtime.planner_request_snapshot)
            self.assertIn("1", tools)
        provider.text_chat.assert_not_awaited()
        manager.update_conversation.assert_not_awaited()
        runtime.planner_request_snapshot = ResponseRequest(provider, "当前会话", history[-5:], cid="cid",
                                                           source=history, selected_indices=set(range(5, 10)))
        await maintain_history(manager, "A", 10, [], trimmed_count=0, trimmed_anchor="", tool_history=tools,
                               provider=provider, runtime=runtime)
        request = provider.text_chat.await_args.kwargs
        self.assertIn("未压缩的回执", request["prompt"])
        self.assertNotIn("消息id：9", request["prompt"])
        self.assertEqual(request["contexts"], history[-5:])
        self.assertIsNone(runtime.planner_request_snapshot)
        self.assertFalse(tools)
        manager.update_conversation.assert_awaited_once()

    async def test_reset_during_summary_does_not_copy_old_state_to_new_history(self) -> None:
        manager = SimpleNamespace(
            get_curr_conversation_id=AsyncMock(return_value="new"),
            get_conversation=AsyncMock(return_value=SimpleNamespace(revision=None, history=[])),
            update_conversation=AsyncMock(),
        )
        with self.assertRaisesRegex(RuntimeError, "历史已变化"):
            await replace_history(manager, "A", [], snapshot={}, source=[{"role": "user", "content": "历史正文"}])
        manager.update_conversation.assert_not_awaited()

    async def test_native_history_shares_one_summary_and_drops_old_tools_and_media(self) -> None:
        root = Path(self.enterContext(TemporaryDirectory()))
        db = SQLiteDatabase(str(root / "conversation.db"))
        self.addAsyncCleanup(db.engine.dispose)
        await db.initialize()
        manager = ConversationManager(db)
        session = "Mock:FriendMessage:42"
        history = [{"role": "user", "content": f"消息id：{i}"} for i in range(8)]
        history[1:1] = [
            {"role": "assistant", "tool_calls": [{"id": "host", "type": "function",
             "function": {"name": "lookup", "arguments": "{}"}}], "content": ""},
            {"role": "tool", "tool_call_id": "host", "content": "宿主结果"},
        ]
        history[-1]["content"] = [
            {"type": "text", "text": "[图片]"}, {"type": "text", "text": "消息id：7"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
        ]
        store = db.conversation_store
        cid = (await store.create(umo=session, platform_id="Mock", content=history)).conversation_id
        manager.session_conversations[session] = cid
        provider = SimpleNamespace(text_chat=AsyncMock(return_value=LLMResponse("assistant", '{"topics":["共同话题"]}')))
        tools = {}
        _, _, _, count, anchor = await maintain_history(
            manager, session, 10, [], trimmed_count=None, trimmed_anchor="", tool_history=tools, provider=provider, cid=cid,
            runtime=SimpleNamespace(planner_request_snapshot=ResponseRequest(provider, "系统", [], cid=cid)),
        )
        saved = (await store.read(cid)).messages
        self.assertEqual(len(saved), 6)
        self.assertIn("共同话题", context_summary_text(saved[0]))
        self.assertIn("宿主结果", provider.text_chat.await_args.kwargs["prompt"])
        self.assertNotIn("base64", provider.text_chat.await_args.kwargs["prompt"])
        self.assertNotIn("image_url", str(saved))
        self.assertNotIn("tool_call", str(saved))
        self.assertIn("消息id：7", str(saved[-1]))
        self.assertEqual((await store.events(cid))[-1].payload["origin"], "plugin")
        self.enterContext(patch("maibot.src.maisaka.chat_loop_service.planner_history", return_value={}))
        messages, _, _ = await build_decision_context(manager, session, "系统", "bot", 10, [], count, anchor, provider=provider)
        self.assertEqual(str(messages).count("共同话题"), 1)
        provider.text_chat.assert_awaited_once()
        await fill_content(manager, session, "7", [{"type": "text", "text": "<image_content>小猫</image_content>"}], cid=cid)
        updated = (await store.read(cid)).messages[-1]["content"]
        self.assertEqual(updated[-1]["text"], "消息id：7")
        self.assertIn("小猫", updated[0]["text"])
        with self.assertRaises(ConversationConflictError):
            await maintain_history(manager, session, 10, [], trimmed_count=0, trimmed_anchor="", tool_history=tools,
                                   provider=provider, cid="other")

    async def test_compaction_commits_with_concurrent_native_appends(self) -> None:
        root = Path(self.enterContext(TemporaryDirectory()))
        db = SQLiteDatabase(str(root / "conversation.db"))
        self.addAsyncCleanup(db.engine.dispose)
        await db.initialize()
        manager = ConversationManager(db)
        session = "Mock:GroupMessage:42"
        history = [{"role": "user", "content": f"消息id：{i}"} for i in range(10)]
        store = db.conversation_store
        cid = (await store.create(umo=session, platform_id="Mock", content=history)).conversation_id
        manager.session_conversations[session] = cid
        blocks = [{"type": "text", "text": "消息id：10"}]
        reply = {"role": "assistant", "content": "新回复"}
        append = store.append

        async def during_summary(**kwargs):
            await save_entries(manager, session, [{"blocks": blocks}])
            return LLMResponse("assistant", '{"topics":["滚动摘要"]}')

        async def race(*args, **kwargs):
            if context_summary_text(kwargs["history"][0]) and writer.await_count == 2:
                latest = await store.read(cid)
                await append(cid, [], history=[*latest.messages, reply], origin="plugin")
            return await append(*args, **kwargs)

        writer = self.enterContext(patch.object(store, "append", side_effect=race))
        provider = SimpleNamespace(text_chat=AsyncMock(side_effect=during_summary))
        runtime = SimpleNamespace(planner_request_snapshot=ResponseRequest(provider, "系统", [], cid=cid))
        turn = SimpleNamespace()
        kept, restored, summary, count, anchor = await asyncio.wait_for(maintain_history(
            manager, session, 10, [], trimmed_count=0, trimmed_anchor="", tool_history={},
            provider=provider, runtime=runtime, turn=turn,
        ), 5)
        saved = (await store.read(cid)).messages
        self.assertEqual(writer.await_count, 3)
        self.assertIn("滚动摘要", context_summary_text(summary))
        self.assertEqual(saved, [summary, *history[-5:], {"role": "user", "content": blocks}, reply])
        self.assertEqual(kept, saved[1:])
        self.assertEqual(restored, kept)
        self.assertEqual(turn.history_source, saved)
        self.assertEqual((count, anchor), (0, ""))
        self.assertIsNone(runtime.planner_request_snapshot)
        provider.text_chat.assert_awaited_once()

    async def test_summary_reloads_edited_history_without_using_stale_tools(self) -> None:
        history = [{"role": "user", "content": f"消息id：{i}"} for i in range(10)]
        conversation = SimpleNamespace(revision=None, history=history)
        manager = SimpleNamespace(get_curr_conversation_id=AsyncMock(return_value="cid"),
                                  get_conversation=AsyncMock(return_value=conversation), update_conversation=AsyncMock())

        async def during_summary(**kwargs):
            conversation.history = [*history[:-1], {"role": "user", "content": "补写的图片描述"}]
            return LLMResponse("assistant", '{"topics":["过期摘要"]}')

        provider = SimpleNamespace(text_chat=AsyncMock(side_effect=during_summary))
        runtime = SimpleNamespace(planner_request_snapshot=ResponseRequest(provider, "系统", [], cid="cid"))
        turn = SimpleNamespace()
        tools = {"0": [{"role": "tool", "tool_call_id": "x", "content": "待压缩"}]}
        kept, restored, summary, _, _ = await maintain_history(
            manager, "A", 10, [], trimmed_count=0, trimmed_anchor="", tool_history=tools,
            provider=provider, runtime=runtime, turn=turn,
        )
        self.assertEqual(turn.history_source, conversation.history)
        self.assertEqual(kept, conversation.history[-5:])
        self.assertEqual(restored, kept)
        self.assertIn("0", tools)
        self.assertIsNone(summary)
        self.assertIsNone(runtime.planner_request_snapshot)
        provider.text_chat.assert_awaited_once()
        manager.update_conversation.assert_not_awaited()

    async def test_summary_does_not_merge_identical_prefix_from_another_conversation(self) -> None:
        history = [{"role": "user", "content": "相同前缀"}]
        manager = SimpleNamespace(get_curr_conversation_id=AsyncMock(return_value="new"),
                                  get_conversation=AsyncMock(return_value=SimpleNamespace(revision=None, history=history)),
                                  update_conversation=AsyncMock())
        with self.assertRaises(ConversationConflictError):
            await replace_history(manager, "A", [], source=history, snapshot={"cid": "old"})
        manager.update_conversation.assert_not_awaited()

    async def test_reset_during_compression_preserves_new_messages(self) -> None:
        session = "Mock:GroupMessage:42"
        history = [{"role": "user", "content": f"消息id：{i}"} for i in range(10)]
        manager = SimpleNamespace(get_curr_conversation_id=AsyncMock(return_value="cid"),
                                  get_conversation=AsyncMock(return_value=SimpleNamespace(revision=None, history=history)),
                                  update_conversation=AsyncMock())

        async def reset(**kwargs):
            async with NativeAgentSession._execution_scope(SimpleNamespace(umo=session, is_main=True)):
                manager.get_conversation.return_value.history = [{"role": "user", "content": "新会话"}]
            return LLMResponse("assistant", '{"topics":["旧会话"]}')

        provider = SimpleNamespace(text_chat=reset)
        with self.assertRaises(ConversationConflictError):
            await asyncio.wait_for(maintain_history(
                manager, session, 10, [], trimmed_count=0, trimmed_anchor="", tool_history={},
                provider=provider, cid="cid",
                runtime=SimpleNamespace(planner_request_snapshot=ResponseRequest(provider, "系统", [], cid="cid")),
            ), 2)
        manager.update_conversation.assert_not_awaited()
