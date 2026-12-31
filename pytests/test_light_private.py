"""轻量私聊的匹配、请求协议和宿主单次日程。"""

from astrbot.api.event import AstrMessageEvent
from astrbot.api.star import Context
from astrbot.core.agent.tool import FunctionTool
from astrbot.core.provider.entities import LLMResponse
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, MagicMock, patch
import json

from maibot.astrbot_compat.core.astrbot_tools import FutureTaskTool
from maibot.astrbot_compat.core.planner_tools import PlannerTurn
from maibot.src.common.prompt_i18n import load_prompt
from maibot.src.config.config import global_config, reload
from maibot.src.maisaka.lightweight import is_lightweight_private_chat
from maibot.src.maisaka.reasoning_engine import Decider


CHAT = "Mock:FriendMessage:A"


class LightPrivateTest(IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.enterContext(patch.dict(vars(global_config)))
        reload({"lightweight_private_chats": "Mock:FriendMessage:A\nOther:FriendMessage:*\n*:FriendMessage:C"})
        self.context = MagicMock(spec=Context)
        self.context.persona_manager = None
        self.context.conversation_manager = MagicMock()
        self.context.get_config.return_value = {}
        self.engine = Decider(context=self.context, profile_enabled=True)
        self.event = MagicMock(spec=AstrMessageEvent)
        self.event.unified_msg_origin = CHAT
        self.event.is_private_chat.return_value = True
        self.event.get_sender_id.return_value = "A"
        self.event.get_extra.return_value = None
        self.event.platform_meta = SimpleNamespace(support_proactive_message=True)

    def test_targets_are_private_only(self) -> None:
        for chat in (CHAT, "Other:FriendMessage:B", "Third:FriendMessage:C"):
            self.assertTrue(is_lightweight_private_chat(chat))
        for chat in ("Mock:GroupMessage:A", "Mock:FriendMessage:B", "Other:GroupMessage:C", "unknown"):
            self.assertFalse(is_lightweight_private_chat(chat))
        reload({})
        self.assertFalse(is_lightweight_private_chat(CHAT))

    def test_reply_and_schedule_follow_the_current_scene(self) -> None:
        self.enterContext(patch.object(global_config.chat, "enable_reply_at", True))
        for session_id, group in ((CHAT, False), ("Mock:GroupMessage:A", True)):
            turn = PlannerTurn(plugin=None, session_id=session_id, user_id="A", tool_specs=[], passive_replyer=False)
            specs = self.engine._visible_specs(turn, self.engine._deferred_specs({}))
            by_name = {spec["name"]: spec["parameters"] for spec in specs}
            self.assertEqual("attach_at" in by_name["reply"]["properties"], group)
            self.assertNotIn("schedule", by_name)
        with patch.object(global_config.experimental, "passive_replyer", False):
            turn = PlannerTurn(plugin=None, session_id=CHAT, user_id="A", tool_specs=[], passive_replyer=True)
            specs = self.engine._visible_specs(turn, self.engine._deferred_specs({}))
            self.assertNotIn("reply", {spec["name"] for spec in specs})

    async def test_planner_turn_keeps_scene_and_mode_after_config_reload(self) -> None:
        service = self.engine.chat_loop_service
        self.enterContext(patch("maibot.astrbot_compat.core.history_compressor.load_history", return_value=[]))
        self.enterContext(patch("maibot.src.maisaka.chat_loop_service.planner_history", return_value={}))
        self.enterContext(patch.object(self.engine, "_host_tools", return_value={}))
        self.enterContext(patch.dict("maibot.astrbot_compat.utils.context._prompt_overrides", {
            "planner_default_private": "主动{{bot_alias_notice}}{{private_chat_attention_block}}",
            "planner_passive_private": "被动{{bot_alias_notice}}{{private_chat_attention_block}}",
            "turn_action": "使用 reply，{{bot_name}}",
            "turn_passive": "输出指导，{{bot_name}}",
            "wait_reminder": "连续等待",
        }))
        self.enterContext(patch.object(global_config.bot, "alias_names", [" 阿麦 ", " "]))
        self.enterContext(patch.multiple(global_config.chat.reply_style, private_chat_prompts="", group_chat_prompt="仅群聊"))
        self.assertEqual(load_prompt("maisaka_wait_reminder"), "连续等待")
        for passive, label, action in ((True, "被动", "输出指导"), (False, "主动", "使用 reply")):
            turn = PlannerTurn(plugin=None, session_id=CHAT, user_id="A", tool_specs=[], passive_replyer=passive,
                               event=self.event)
            prompt, _ = await service._build_request_messages(self.event, CHAT, [], MagicMock(), turn)
            self.assertIn(label + "，还有人叫你阿麦", prompt)
            self.assertNotIn("仅群聊", prompt)
            with patch.object(global_config.experimental, "passive_replyer", not passive):
                definitions, _ = self.engine._build_action_tool_definitions(turn, [])
                self.assertEqual("reply" in {spec["name"] for spec in definitions}, not passive)
                self.assertEqual(service._tail_user_messages(turn)[-1]["content"], action + "，" + global_config.bot.nickname)

    async def test_visible_tools_and_wait(self) -> None:
        self.enterContext(patch.object(global_config.a_memorix.plugin, "enabled", True))
        deferred = self.engine._deferred_specs({})
        turn = PlannerTurn(plugin=None, session_id=CHAT, user_id="A", tool_specs=[], passive_replyer=True,
                           lightweight_private=True)
        specs = self.engine._visible_specs(turn, deferred)
        by_name = {s["name"]: s["parameters"] for s in specs}
        self.assertEqual(set(by_name), {"wait", "tool_search", "view_forward_message", "query_memory", "query_person_profile"})
        self.assertEqual(set(by_name["query_memory"]["properties"]), {"query"})
        self.assertEqual(by_name["query_person_profile"]["required"], ["person_name"])
        self.assertEqual(by_name["wait"]["properties"], {})
        turn = PlannerTurn(plugin=None, session_id=CHAT, user_id="A", tool_specs=specs, passive_replyer=True,
                           deferred_specs=deferred, lightweight_private=True)
        self.assertIsNone(turn.runtime.spec_of("read_tool_result"))
        found = await turn.runtime.execute("tool_search", {"query": "read_tool_result"})
        self.assertIn("加入可用工具列表", found["content"])
        self.assertNotIn("result_id", found["content"])
        repeated = await turn.runtime.execute("tool_search", {"query": "read_tool_result"})
        self.assertIn("此前已发现", repeated["content"])
        self.assertEqual(repeated["newly_discovered_tool_names"], [])
        history = [
            {"role": "assistant", "tool_calls": [{"id": "s", "function": {"name": "tool_search"}}]},
            {"role": "tool", "tool_call_id": "s", "content": repeated["content"]},
        ]
        self.enterContext(patch.object(self.engine, "_host_tools", return_value={}))
        definitions, directory = self.engine._build_action_tool_definitions(turn, history)
        self.assertEqual(directory, "")
        self.assertEqual([spec["name"] for spec in definitions].count("read_tool_result"), 1)
        self.assertIsNotNone(turn.runtime.spec_of("read_tool_result"))
        read = await turn.runtime.execute("read_tool_result", {"result_id": "missing"})
        self.assertIn("没有找到编号", read["content"])
        self.assertFalse((await turn.runtime.execute("wait", {"seconds": 0}))["success"])
        self.assertTrue((await turn.runtime.execute("wait", {}))["pause"])
        self.assertIsNone(turn.wait_seconds)
        group = PlannerTurn(plugin=None, session_id="Mock:GroupMessage:A", user_id="A", tool_specs=[], passive_replyer=False)
        regular = self.engine._visible_specs(group, self.engine._deferred_specs({}))
        self.assertIn("reply", [spec["name"] for spec in regular])

    async def test_unexpanded_tool_failures_and_passive_reply_use_planner_guidance(self) -> None:
        turn = PlannerTurn(plugin=None, session_id=CHAT, user_id="A", tool_specs=[], passive_replyer=True,
                           lightweight_private=True, deferred_specs={
                               "plugin_query": {"name": "plugin_query", "description": "查询", "parameters": {}},
                           })
        with patch.object(turn.runtime, "execute", return_value={"success": True, "content": ""}) as execute:
            results = await self.engine._execute_tool_calls(turn, [
                ("plugin_query", {}, "q"), ("missing", {}, "m"), ("reply", {}, "r"),
            ])
            execute.assert_not_awaited()
        self.assertTrue(all(not item["success"] for item in results))
        self.assertIn("轻量模式未提供该工具", results[0]["content"])
        self.assertIn("请通过 tool_search", results[0]["content"])
        self.assertNotIn("tool_search", results[1]["content"])
        self.assertIn("被动式 replyer 不调用 reply", results[2]["content"])
        self.assertIsNone(turn.reply)
        turn.lightweight_private = False
        turn.runtime.active_specs = {"known": {"name": "known"}}
        with patch.object(turn.runtime, "execute", side_effect=[
            {"success": False, "content": "参数错误"}, {"success": False, "content": "参数错误"},
            {"success": True, "content": "完成"},
        ]):
            results = await self.engine._execute_tool_calls(turn, [
                ("known", {}, "a"), ("plugin_query", {}, "b"), ("plugin_query", {}, "c"),
            ])
        self.assertEqual(results[0]["content"], "参数错误")
        self.assertIn("参数错误\n请通过 tool_search", results[1]["content"])
        self.assertEqual(results[2]["content"], "完成")

    async def test_tool_search_top_level_by_default(self) -> None:
        reload({})
        module = "maibot.src.maisaka.reasoning_engine."
        root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch(module + "get_instance_root", return_value=root))
        self.enterContext(patch(module + "supports_modality", return_value=False))
        self.enterContext(patch.object(self.engine, "_host_tools", return_value={}))
        provider = SimpleNamespace()
        self.enterContext(patch.object(self.engine, "_resolve_provider", return_value=provider))
        self.enterContext(patch.object(self.engine.chat_loop_service, "_build_request_messages", return_value=("系统", [])))
        self.enterContext(patch.object(self.engine, "_build_planner_injected_user_messages", return_value=[]))
        provider.text_chat = AsyncMock(side_effect=[
            LLMResponse("assistant", "", tools_call_name=["tool_search"],
                        tools_call_args=[{"query": "view_forward_message"}], tools_call_ids=["s"]),
            LLMResponse("assistant", "", tools_call_name=["wait"], tools_call_args=[{}], tools_call_ids=["w"]),
        ])
        request = self.enterContext(patch.object(self.engine, "_request_planner", wraps=self.engine._request_planner))
        await self.engine._run_planner_loop(self.event, CHAT, [{"message_id": "1", "sender_id": "A"}])
        before, after = request.await_args_list
        self.assertEqual(before.args[1], "系统")
        self.assertEqual(before.args[1], after.args[1])
        self.assertIn("view_forward_message:", before.args[3][0]["content"])
        self.assertNotIn("以下工具当前未直接暴露", str(after.args[3]))
        self.assertIsNone(before.args[4].get_tool("view_forward_message"))
        self.assertIsNotNone(after.args[4].get_tool("view_forward_message"))

    async def test_tool_search_refreshes_availability_and_loading_mode(self) -> None:
        self.enterContext(patch.object(global_config.experimental, "tool_search_tail_loading", True))
        parameters = {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}
        tool = FunctionTool(name="plugin_query", description="查询插件", parameters=parameters)
        tools = {tool.name: tool, "spawn_agent": FunctionTool(name="spawn_agent", description="代理", parameters={})}
        self.enterContext(patch.object(self.engine, "_host_tools", return_value=tools))
        turn = PlannerTurn(plugin=None, session_id=CHAT, user_id="A", tool_specs=[], passive_replyer=True,
                           lightweight_private=True)
        before, directory = self.engine._build_action_tool_definitions(turn, [])
        self.assertIn("plugin_query", directory)
        self.assertNotIn("spawn_agent", directory)
        missing = await turn.runtime.execute("tool_search", {"query": "missing"})
        self.assertEqual(json.loads(missing["content"])["status"], "not_found")
        self.assertEqual(json.loads(missing["content"])["tools"], [])
        result = await turn.runtime.execute("tool_search", {"query": tool.name})
        history = [
            {"role": "assistant", "tool_calls": [{"id": "s", "function": {"name": "tool_search"}}]},
            {"role": "tool", "tool_call_id": "s", "content": result["content"]},
        ]
        self.assertEqual(self.engine._build_action_tool_definitions(turn, history), (before, directory))
        self.assertIsNotNone(turn.runtime.spec_of(tool.name))
        global_config.experimental.tool_search_tail_loading = False
        repeated = await turn.runtime.execute("tool_search", {"query": tool.name})
        self.assertEqual(json.loads(repeated["content"])["newly_discovered_tool_names"], [])
        tool.parameters["properties"]["query"]["type"] = "integer"
        after, remaining = self.engine._build_action_tool_definitions(turn, history)
        self.assertNotIn(tool.name, remaining)
        self.assertEqual(after[-1]["parameters"]["properties"]["query"]["type"], "integer")
        self.assertEqual(json.loads(result["content"])["tools"][0]["parameters"]["properties"]["query"]["type"], "string")
        tools.pop(tool.name)
        self.assertEqual(self.engine._build_action_tool_definitions(turn, history)[0], before)
        self.assertIsNone(turn.runtime.spec_of(tool.name))
        tools[tool.name] = tool
        history[-1]["content"] = "## plugin_query（本次新发现）\n查询插件"
        self.assertEqual(self.engine._build_action_tool_definitions(turn, history)[0], after)
        self.assertEqual(self.engine._build_action_tool_definitions(turn, history[1:]), (before, directory))
        self.assertIsNone(turn.runtime.spec_of(tool.name))

    def test_tool_search_only_uses_one_receipt_per_current_call(self) -> None:
        self.enterContext(patch.object(self.engine, "_host_tools", return_value={
            name: FunctionTool(name=name, description=name, parameters={}) for name in ("first", "second")
        }))
        turn = PlannerTurn(plugin=None, session_id=CHAT, user_id="A", tool_specs=[], passive_replyer=True,
                           lightweight_private=True)
        search = {"role": "assistant", "tool_calls": [{"id": "s", "function": {"name": "tool_search"}}]}
        receipt = {"role": "tool", "tool_call_id": "s", "content": "- second（本次新发现）"}
        history = [
            search, {**receipt, "content": "- first（本次新发现）"}, receipt,
            search, {**receipt, "success": False},
            {"role": "assistant", "tool_calls": [{"id": "s", "function": {"name": "first"}}]}, receipt,
            search, {"role": "user", "content": "其他消息"}, receipt,
        ]
        self.engine._build_action_tool_definitions(turn, history)
        self.assertIsNotNone(turn.runtime.spec_of("first"))
        self.assertIsNone(turn.runtime.spec_of("second"))
        self.engine._build_action_tool_definitions(turn, [search, receipt])
        self.assertIsNone(turn.runtime.spec_of("first"))
        self.assertIsNotNone(turn.runtime.spec_of("second"))

    async def test_passive_turn_no_references(self) -> None:
        root = Path(self.enterContext(TemporaryDirectory()))
        module = "maibot.src.maisaka.reasoning_engine."
        self.enterContext(patch(module + "get_instance_root", return_value=root))
        self.enterContext(patch(module + "supports_modality", return_value=False))
        provider = SimpleNamespace(text_chat=AsyncMock(side_effect=[
            LLMResponse("assistant", "简短打个招呼"),
            LLMResponse("assistant", '{"msg_id":"1","parts":[{"type":"at","msg_id":"1"},{"type":"reply"}]}'),
            LLMResponse("assistant", '{"msg_id":"1","parts":[{"type":"reply"}]}'),
        ]))
        self.enterContext(patch.object(self.engine, "_resolve_provider", return_value=provider))
        self.enterContext(patch.object(self.engine, "_host_tools", return_value={}))
        self.enterContext(patch.object(global_config.planner_tools, "host_tools_enabled", False))

        async def build(manager, session, prompt, *args, **kwargs):
            return [{"role": "system", "content": prompt}, {"role": "user", "content": "你好"}], 0, ""

        self.enterContext(patch("maibot.src.maisaka.chat_loop_service.build_decision_context", side_effect=build))
        request = self.enterContext(patch.object(self.engine, "_request_planner", wraps=self.engine._request_planner))
        refs = self.enterContext(patch.object(self.engine, "_build_planner_injected_user_messages", new=AsyncMock()))
        decision = await self.engine._run_planner_loop(self.event, CHAT, [{"message_id": "1", "sender_id": "A"}])
        self.assertEqual(decision["reply_reference"], "简短打个招呼")
        self.assertIsNone(decision["wait_seconds"])
        self.assertEqual(request.await_args.kwargs["tool_choice"], "auto")
        self.assertIn("无参数的 wait()", request.await_args.args[1])
        self.assertNotIn("{{", request.await_args.args[1])
        refs.assert_not_awaited()
        self.assertEqual(decision["reply_message_id"], "1")
        self.assertEqual(decision["reply_supplement"].media, [])
        planner, first, retry = provider.text_chat.await_args_list
        self.assertEqual(planner.kwargs["system_prompt"], first.kwargs["system_prompt"])
        self.assertIn('"allow_at": false', first.kwargs["prompt"])
        self.assertNotIn("AtNode", first.kwargs["prompt"])
        self.assertIn("简短打个招呼", first.kwargs["prompt"])
        self.assertEqual(retry.kwargs["contexts"], [
            *first.kwargs["contexts"], {"role": "user", "content": first.kwargs["prompt"]},
        ])
        self.assertIn("@ 用户已关闭", retry.kwargs["prompt"])
        self.assertNotIn("简短打个招呼", retry.kwargs["prompt"])
        self.assertEqual(first.kwargs["system_prompt"], request.await_args.args[1])
        self.assertEqual(first.kwargs["contexts"][-1]["content"], request.await_args.args[2])

    async def test_passive_private_invalid_target_and_tool_call_abort(self) -> None:
        reload({"passive_replyer": True})
        root = Path(self.enterContext(TemporaryDirectory()))
        module = "maibot.src.maisaka.reasoning_engine."
        self.enterContext(patch(module + "get_instance_root", return_value=root))
        self.enterContext(patch(module + "supports_modality", return_value=False))
        provider = SimpleNamespace(text_chat=AsyncMock(side_effect=[
            LLMResponse("assistant", "打招呼"),
            LLMResponse("assistant", '{"msg_id":"其他会话","parts":[{"type":"reply"}]}'),
            LLMResponse("assistant", '{"msg_id":null,"parts":[{"type":"reply"}]}', tools_call_name=["wait"]),
        ]))
        self.enterContext(patch.object(self.engine, "_resolve_provider", return_value=provider))
        self.enterContext(patch.object(self.engine, "_host_tools", return_value={}))
        self.enterContext(patch.object(self.engine.chat_loop_service, "_build_request_messages", return_value=("系统", [])))
        self.enterContext(patch.object(self.engine, "_build_planner_injected_user_messages", return_value=[]))
        execute = self.enterContext(patch.object(self.engine, "_execute_tool_calls", new=AsyncMock()))
        decision = await self.engine._run_planner_loop(self.event, CHAT, [{"message_id": "1", "sender_id": "A"}])
        self.assertFalse(decision["should_reply"])
        self.assertEqual(provider.text_chat.await_count, 3)
        self.assertIn("资源不存在", provider.text_chat.await_args.kwargs["prompt"])
        self.assertIn("不得调用工具", decision["reason"])
        execute.assert_not_awaited()

    async def test_schedule_uses_sender_and_single_run(self) -> None:
        self.context.cron_manager = MagicMock()
        manager = self.context.cron_manager
        manager.add_active_job = AsyncMock(return_value=SimpleNamespace(job_id="local", name="MaiBot 单次日程", next_run_time=None))
        manager.get_next_run_time.return_value = None
        host_tools = {"future_task": FutureTaskTool()}
        turn = PlannerTurn(plugin=None, session_id=CHAT, user_id="A", tool_specs=[], passive_replyer=True,
                           lightweight_private=True)
        specs = self.engine._visible_specs(turn, self.engine._deferred_specs(host_tools))
        turn = PlannerTurn(plugin=SimpleNamespace(context=self.context), event=self.event, host_tools=host_tools,
                           session_id=CHAT, user_id="A", tool_specs=specs, passive_replyer=True, lightweight_private=True)
        result = await turn.runtime.execute("schedule", {"action": "add", "delay_seconds": 60, "text": "喝水"})
        self.assertIn("Scheduled future task", result["content"])
        kwargs = manager.add_active_job.await_args.kwargs
        self.assertTrue(kwargs["run_once"])
        self.assertEqual(kwargs["payload"]["session"], CHAT)
        self.assertEqual(kwargs["payload"]["sender_id"], "A")
        self.context.get_config.return_value = {"timezone": "Asia/Shanghai"}
        await turn.runtime.execute("schedule", {"action": "add", "due_at": "2099-01-02T09:00:00", "text": "吃饭"})
        self.assertEqual(manager.add_active_job.await_args.kwargs["run_at"].isoformat(), "2099-01-02T09:00:00+08:00")
        invalid = await turn.runtime.execute("schedule", {"action": "add", "delay_seconds": True, "text": "喝水"})
        self.assertFalse(invalid["success"])
        self.assertFalse(invalid["pause"])
        self.assertIn("delay_seconds", invalid["content"])
        manager.list_jobs = AsyncMock(return_value=[SimpleNamespace(
            job_id="other", name="MaiBot 单次日程", run_once=True, payload={"session": CHAT, "sender_id": "B"})])
        self.assertEqual(json.loads((await turn.runtime.execute("schedule", {"action": "list"}))["content"]), [])
        rejected = await turn.runtime.execute("schedule", {"action": "cancel", "todo_id": "other"})
        self.assertFalse(rejected["success"])
        self.assertIn("当前私聊", rejected["content"])
        manager.delete_job.assert_not_called()
