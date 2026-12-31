"""运行时对齐：wait 状态、连续等待计数与 deferred tools 上下文同步。"""

from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase, TestCase
import asyncio
import json

from maibot.src.maisaka.runtime import ChatRuntime, DeferredToolRuntime


class WaitForWakeTest(IsolatedAsyncioTestCase):
    async def test_timeout_wakes_and_consume_clears_bound_identity(self) -> None:
        runtime = ChatRuntime(SimpleNamespace(), "Mock:FriendMessage:A")
        self.assertEqual(runtime._agent_state, "stop")
        self.assertFalse(await runtime.wait_for_wake(0, tool_call_id="call-1", logical_turn_id="turn-1"))
        self.assertEqual(runtime._agent_state, "running")
        self.assertEqual(runtime._consecutive_wait_count, 1)
        tool_call_id, logical_turn_id, elapsed, requested = runtime._consume_pending_wait_state()
        self.assertEqual((tool_call_id, logical_turn_id, requested), ("call-1", "turn-1", 0))
        self.assertGreaterEqual(elapsed, 0)
        self.assertIsNone(runtime._pending_wait_tool_call_id)
        self.assertIsNone(runtime._pending_wait_logical_turn_id)
        with self.assertRaises(RuntimeError):
            runtime._consume_pending_wait_state()

    async def test_message_wake_consumes_its_call_and_keeps_pending(self) -> None:
        runtime = ChatRuntime(SimpleNamespace(), "Mock:FriendMessage:A")
        message = {"message_id": "m-1"}
        runtime.pending.append(message)
        self.assertTrue(await runtime.wait_for_wake(0, tool_call_id="call-2", logical_turn_id="turn-2"))
        self.assertEqual(runtime.pending, [message])
        self.assertEqual(runtime._consume_pending_wait_state()[:2], ("call-2", "turn-2"))
        self.assertEqual(runtime._agent_state, "running")

    async def test_wait_state_requires_tool_call_and_logical_turn_id(self) -> None:
        runtime = ChatRuntime(SimpleNamespace(), "Mock:FriendMessage:A")
        with self.assertRaises(ValueError):
            runtime._enter_wait_state(seconds=1, tool_call_id="", logical_turn_id="turn-3")
        with self.assertRaises(ValueError):
            runtime._enter_wait_state(seconds=1, tool_call_id="call-3", logical_turn_id="")
        self.assertEqual(runtime._agent_state, "stop")

    async def test_cancel_clears_wait_state_and_stop_resets_consecutive_count(self) -> None:
        runtime = ChatRuntime(SimpleNamespace(), "Mock:FriendMessage:A")
        task = asyncio.create_task(runtime.wait_for_wake(30, tool_call_id="call-4", logical_turn_id="turn-4"))
        await asyncio.sleep(0)
        self.assertEqual(runtime._agent_state, "wait")
        self.assertTrue(runtime.is_locked())
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertIsNone(runtime._pending_wait_tool_call_id)
        self.assertIsNone(runtime._pending_wait_logical_turn_id)
        self.assertEqual(runtime._agent_state, "running")
        self.assertEqual(runtime._consecutive_wait_count, 1)
        with self.assertRaises(RuntimeError):
            runtime._consume_pending_wait_state()
        await runtime.wait_for_wake(0, tool_call_id="call-5", logical_turn_id="turn-5")
        self.assertEqual(runtime._consecutive_wait_count, 2)
        runtime._reply_finished.clear()
        await runtime.release()
        self.assertEqual((runtime._agent_state, runtime._consecutive_wait_count), ("stop", 0))
        self.assertIsNone(runtime._pending_wait_tool_call_id)


class DeferredToolRuntimeTest(TestCase):
    def setUp(self) -> None:
        self.tools = {
            name: {"name": name, "description": description, "parameters": {"type": "object", "properties": {}}}
            for name, description in (("browse", "打开网页"), ("calc", "计算"))
        }
        self.runtime = DeferredToolRuntime([], self.tools)
        self.runtime._tool_search_tail_loading = False
        self.search = {"role": "assistant", "content": "", "tool_calls": [
            {"id": "s1", "function": {"name": "tool_search", "arguments": "{}"}},
        ]}
        self.result = {"role": "tool", "tool_call_id": "s1", "content": json.dumps({"matched_tool_names": ["browse"]})}

    def test_search_matches_name_prefix_description_and_limit(self) -> None:
        runtime = self.runtime
        runtime.update_deferred_tool_specs([*self.tools.values(), {**self.tools["browse"], "name": "browser"}])
        self.assertEqual([spec.name for spec in runtime.search_deferred_tool_specs("browse", limit=5)], ["browse", "browser"])
        self.assertEqual([spec.name for spec in runtime.search_deferred_tool_specs("br", limit=5)], ["browse", "browser"])
        self.assertEqual([spec.name for spec in runtime.search_deferred_tool_specs("计算", limit=5)], ["calc"])
        self.assertEqual([spec.name for spec in runtime.search_deferred_tool_specs("browse", limit=1)], ["browse"])
        self.assertEqual(runtime.search_deferred_tool_specs("ghost", limit=5), [])

    def test_discover_and_reminder_track_undiscovered_tools(self) -> None:
        runtime = self.runtime
        reminder = runtime.build_deferred_tools_reminder()
        self.assertIn("1. browse: 打开网页", reminder)
        self.assertIn("2. calc", reminder)
        self.assertEqual(runtime.discover_deferred_tools([" browse ", "visible", "ghost", "browse"]), ["browse"])
        self.assertEqual(runtime.discover_deferred_tools(["browse"]), [])
        self.assertEqual([spec.name for spec in runtime.get_discovered_deferred_tool_specs()], ["browse"])
        self.assertNotIn("browse", runtime.build_deferred_tools_reminder())
        runtime.discover_deferred_tools(["calc"])
        self.assertEqual(runtime.build_deferred_tools_reminder(), "")
        # 末尾加载模式下目录不随发现收缩。
        runtime._tool_search_tail_loading = True
        self.assertIn("1. browse", runtime.build_deferred_tools_reminder())
        self.assertEqual(DeferredToolRuntime([], None).build_deferred_tools_reminder(), "")

    def test_pool_refresh_drops_stale_discoveries_only_for_missing_tools(self) -> None:
        runtime = self.runtime
        runtime.discover_deferred_tools(["browse", "calc"])
        runtime.update_deferred_tool_specs([self.tools["calc"]])
        self.assertEqual(runtime.discovered_tool_names, {"calc"})
        self.assertEqual(list(runtime.deferred_tool_specs_by_name), ["calc"])

    def test_context_eviction_and_incomplete_receipts_withdraw_tools(self) -> None:
        runtime = self.runtime
        runtime.sync_discovered_deferred_tools_with_context([self.search, self.result])
        self.assertEqual(runtime.discovered_tool_names, {"browse"})
        reply = {**self.search, "tool_calls": [{"id": "s1", "function": {"name": "reply", "arguments": "{}"}}]}
        for history in ([self.search], [self.result], [self.search, {**self.result, "success": False}],
                        [reply, self.result], [self.search, {**self.result, "tool_call_id": "orphan"}]):
            runtime.sync_discovered_deferred_tools_with_context(history)
            self.assertEqual(runtime.discovered_tool_names, set())

    def test_plain_text_receipt_parses_and_call_ids_scope_to_preceding_assistant(self) -> None:
        content = "已找到 2 个 deferred tools：\n- browse（本次新发现）\n- calc（此前已发现）\n- ghost（本次新发现）"
        self.runtime.sync_discovered_deferred_tools_with_context([self.search, {**self.result, "content": content}])
        self.assertEqual(self.runtime.discovered_tool_names, {"browse", "calc"})
        self.runtime.sync_discovered_deferred_tools_with_context([
            self.search, self.result, {"role": "assistant", "content": "收到"}, {**self.result, "content": content},
        ])
        self.assertEqual(self.runtime.discovered_tool_names, {"browse"})
