"""宿主接入边界：学习作用域、证据、工具历史和媒体。"""

from astrbot.core.agent.tool import FunctionTool
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, MagicMock, patch
import asyncio
import json
import numpy as np
import sqlite3

from maibot.astrbot_compat.core.planner_tools import PlannerTurn
from maibot.astrbot_compat.utils import MESSAGE_ID_PREFIX, PlannerTraceStore
from maibot.main import MaiBot
from maibot.src.chat.message_receive.message import MessageInfo, SessionMessage, UserInfo
from maibot.src.chat.replyer import expression_vector_index as index_module
from maibot.src.chat.replyer.expression_vector_index import IndexedExpression, l2_normalize
from maibot.src.common.data_models.message_component_data_model import MessageSequence
from maibot.src.common.feature_hooks import FeatureHooks
from maibot.src.common.utils.utils_config import ChatConfigUtils
from maibot.src.config import config
from maibot.src.config.config import global_config
from maibot.src.config.official_configs import GlobalConfig, TalkRuleGroup, TalkRuleGroups, TalkRulesItem
from maibot.src.learners.expression_learner import ExpressionLearner
from maibot.src.learners.jargon_learner import JargonLearner, JargonLearningSourceItem
from maibot.src.maisaka.context.image_attachment import resolve_context_image
from maibot.src.maisaka.context.planner_history import planner_history
from maibot.src.maisaka.chat_loop_service import build_decision_context
from maibot.src.plugin_runtime.host.hook_dispatcher import HookAbortedError, HookHandlerExecutionResult
from maibot.src.plugin_runtime.host.hook_spec_registry import HookSpec
from maibot.src.services.embedding_service import EmbeddingService
from maibot.src.services.expression_vector_service import ExpressionVectorService
from maibot.src.services.memory_flow_service import PersonFactWritebackService
from maibot.src.storage import MemoryStore


class FeatureExtensionsTest(IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.store = MemoryStore(self.root / "features.db")
        self.addCleanup(self.store.close)
        self.provider = MagicMock(provider_config={"id": "test", "embedding_model": "first"})
        self.provider.get_dim.return_value = 2
        self.provider.get_embeddings = AsyncMock(side_effect=lambda texts: [[1., 0.] for _ in texts])
        context = MagicMock()
        context.get_all_embedding_providers.return_value = [self.provider]
        self.embedding = EmbeddingService(context, "test")
        self.service = ExpressionVectorService(self.store, self.embedding)
        self.addAsyncCleanup(self.service.stop)
        self.enterContext(patch.object(index_module, "HISTORY_BACKFILL_MAX_INTERVAL_SECONDS", 0.0))
        self.enterContext(patch.object(index_module, "HISTORY_BACKFILL_MIN_INTERVAL_SECONDS", 0.0))

    def test_jargon_local_global_and_revocation(self) -> None:
        for chat, meaning in (("A", "橙子"), ("B", "苹果")):
            item = self.store.upsert_jargon(chat, "飞花", sources=[("1", meaning)])
            self.store.update_jargon(item["id"], meaning, is_jargon=True)
            self.assertEqual(self.store.list_injectable_jargons(chat)[0]["meaning"], meaning)
        self.assertEqual(len(self.store.all_jargons(search="飞花")), 2)
        with patch.object(global_config.jargon, "jargon_groups", "A,C\nB,D"):
            self.assertEqual(self.store.list_injectable_jargons("C")[0]["meaning"], "橙子")
            self.assertEqual(self.store.list_injectable_jargons("D")[0]["meaning"], "苹果")
            self.assertEqual(self.store.jargon_sources(item["id"], "D"), [])
        self.assertEqual(self.store.list_injectable_jargons("C"), [])
        self.store.update_jargon(item["id"], "苹果", is_global=True)
        self.assertEqual(self.store.list_injectable_jargons("C")[0]["meaning"], "苹果")
        self.store.delete_jargons([item["id"]])
        self.assertEqual(self.store.jargon_sources(item["id"], "B"), [])

    async def test_select_review_and_self_exclusion(self) -> None:
        model = AsyncMock(return_value='{"selected_ids":[1,1,2,99]}')
        learner = ExpressionLearner(self.store, model, self.service)
        for chat in ("A", "B"):
            self.store.upsert_expression(chat, "告别", "下次聊")
        for i in range(9):
            self.store.upsert_expression("A", "告别", f"下次聊{i}")
        pool = self.store.list_expressions("A") + self.store.list_expressions("B")
        self.enterContext(patch.object(global_config.expression, "use_vector_expression", True))
        self.service.start(self.embedding)
        await self.service.index._history_backfill_task
        for _ in range(2):
            selected = await learner.select_expressions("A", "再见", pool, 3)
            self.assertEqual([item["id"] for item in selected], [1])
        self.assertEqual(self.provider.get_embeddings.await_count, 3 + len(pool) + 2)
        item = SessionMessage(session_id="A", message_id="m", message_info=MessageInfo(UserInfo("99", "自己")),
                              raw_message=MessageSequence([]).text("飞花"), is_bot=True)
        model.return_value = '[{"content":"飞花","id":"1"}]'
        self.assertEqual((await JargonLearner(self.store, model).learn("A", [item])).accepted, 0)
        model.return_value = '[{"situation":"告别","style":"拜拜","id":"1"}]'
        self.assertEqual((await learner.learn("A", [item])).written, 0)
        item.is_bot = False
        with patch("maibot.src.learners.expression_learner.check_expression_suitability", return_value=(False, "不合适", None)):
            self.assertEqual((await learner.learn("A", [item])).rejected, 1)
        self.assertEqual(self.store.get_recent_ai_review_logs("A")[0]["reason"], "不合适")
        self.assertFalse(self.store.get_recent_ai_review_logs("B"))
        self.store.hooks.listeners["expression.learn.after_extract"].append(AsyncMock(return_value=False))
        self.assertEqual((await learner.learn("A", [item], reflect=False)).written, 0)

    def test_expression_cluster_selection_limits_and_repeated_vectors(self) -> None:
        index = self.service.index
        vectors = np.random.default_rng(24).normal(size=(100, 32))
        vectors[20:55] = vectors[0]
        vectors = l2_normalize(vectors)
        labels = index._run_kmeans(vectors, cluster_count=80)
        np.testing.assert_array_equal(labels, index._run_kmeans(vectors, cluster_count=80))
        self.assertEqual(len(set(labels)), 80)
        candidates = [IndexedExpression(i, "情景", "风格", 1, "", "", "test", 32, int(label), i)
                      for i, label in enumerate(labels)]
        args = dict(indexed_candidates=candidates, profile_vectors=vectors, cluster_pool_size=16,
                    profile_cluster_centers=index._build_cluster_centers_from_labels(vectors, labels, 80))
        selected = index._score_indexed_candidates(query_embedding=vectors[1], candidate_pool_size=120, **args)
        self.assertEqual(len({item["id"] for item in selected}), 50)
        self.assertEqual(selected, index._score_indexed_candidates(query_embedding=vectors[1], candidate_pool_size=50, **args))
        self.assertEqual(selected[0]["id"], 1)
        with self.assertRaisesRegex(ValueError, "维度"):
            index._score_indexed_candidates(query_embedding=[1., 0.], candidate_pool_size=2, **args)

    async def test_expression_mmr_diversifies_selection_and_reuses_embeddings(self) -> None:
        model = AsyncMock(return_value='{"selected_ids":[2,1,3,4]}')
        learner = ExpressionLearner(self.store, model, self.service)
        for style in ("复读对方原句", "整句复读", "反问一句"):
            self.store.upsert_expression("A", "玩梗", style)
        for i in range(7):
            self.store.upsert_expression("A", "告别", f"再见{i}")
        pool = self.store.list_expressions("A")
        vectors = {
            "情景：玩梗\n风格：复读对方原句": [8., 6.], "情景：玩梗\n风格：整句复读": [7.9, 6.1],
            "情景：玩梗\n风格：反问一句": [7.6, -6.5], "情景：玩梗\n风格：接谐音梗": [0., 1.], "接梗": [1., 0.],
        }
        embed = self.provider.get_embeddings
        embed.side_effect = lambda texts: [vectors.get(text, [-1., 0.]) for text in texts]
        self.enterContext(patch.multiple(global_config.expression, expression_vector_candidate_pool_size=2,
                                         use_vector_expression=True))
        self.assertEqual(await learner.select_expressions("A", "接梗", pool, 3), [])
        model.assert_not_awaited()
        self.service.start(self.embedding)
        await self.service.index._history_backfill_task
        chosen = await learner.select_expressions("A", "接梗", pool, 3)
        self.assertEqual([item["id"] for item in chosen], [1, 3])
        prompt = model.await_args.kwargs["system_prompt"]
        self.assertIn("复读对方原句", prompt)
        self.assertIn("反问一句", prompt)
        self.assertNotIn("整句复读", prompt)
        self.assertTrue(Path(self.service.index_path).is_file())
        self.assertEqual(embed.await_count, 3 + 10 + 1)
        await self.service.stop()
        restarted = ExpressionVectorService(self.store, self.embedding)
        self.addAsyncCleanup(restarted.stop)
        embed.reset_mock()
        restarted.start(self.embedding)
        await restarted.index._history_backfill_task
        self.assertEqual(embed.await_count, 3)
        self.assertEqual(restarted.index.get_history_backfill_progress(index_path=restarted.index_path)["completed"], 10)
        self.store.upsert_expression("A", "玩梗", "接谐音梗")
        restarted.index.ensure_history_backfill_task(index_path=restarted.index_path, force=True)
        await restarted.index._history_backfill_task
        embed.assert_awaited_with(["情景：玩梗\n风格：接谐音梗"])
        self.assertEqual(embed.await_count, 4)
        self.provider.provider_config["embedding_model"] = "second"
        restarted.start(self.embedding)
        await restarted.index._history_backfill_task
        self.assertEqual(embed.await_count, 4 + 3 + 11)
        spaces = await restarted.list_vector_spaces()
        self.assertEqual(spaces["items"][0]["vector_count"], 11)
        self.assertEqual((await restarted.delete_vector_space(spaces["target_space_id"]))["error"], "vector_space_in_use")

    async def test_expression_backfill_isolates_failed_items_and_rechecks_deleted_rows(self) -> None:
        self.enterContext(patch.object(global_config.expression, "use_vector_expression", True))
        for i in range(12):
            self.store.upsert_expression("A", "跟风", f"复读{i}")

        async def embed(texts):
            if texts == ["情景：跟风\n风格：复读0"]:
                raise ValueError("测试单条失败")
            if texts == ["情景：跟风\n风格：复读1"]:
                self.store.delete_expressions([2])
            return [[1., 0.]]

        self.provider.get_embeddings.side_effect = embed
        self.service.start(self.embedding)
        await self.service.index._history_backfill_task
        progress = self.service.index.get_history_backfill_progress(index_path=self.service.index_path)
        self.assertEqual((progress["completed"], progress["total"]), (10, 11))
        stored = json.loads(Path(self.service.index_path).read_text())
        self.assertEqual({item["id"] for item in stored["expressions"]}, set(range(3, 13)))
        self.assertEqual(stored["cluster_maintenance"]["state"], "STABLE")

    async def test_expression_service_cancels_inflight_backfill(self) -> None:
        self.enterContext(patch.object(global_config.expression, "use_vector_expression", True))
        started = asyncio.Event()

        async def embed(texts):
            started.set()
            await asyncio.Event().wait()

        self.provider.get_embeddings.side_effect = embed
        self.service.start(self.embedding)
        await asyncio.wait_for(started.wait(), 3)
        task = self.service.index._history_backfill_task
        self.service.start(self.embedding)
        self.assertIs(self.service.index._history_backfill_task, task)
        await self.service.stop()
        self.assertTrue(task.cancelled())
        self.assertIsNone(self.service.index._history_backfill_task)
        self.assertFalse(Path(self.service.index_path).exists())

    async def test_expression_hooks_run_before_source_filter_and_ai_review(self) -> None:
        source = SessionMessage(
            session_id="A", message_id="1", message_info=MessageInfo(UserInfo("11", "甲")),
            raw_message=MessageSequence([]).text("下次聊"),
        )
        model = AsyncMock(return_value=json.dumps([
            {"situation": "告别", "style": "来源无效", "id": "2"},
            {"situation": "告别", "style": "使用拜拜", "id": "1"},
            {"situation": "告别", "style": "回聊", "id": "1"},
        ]))
        learner = ExpressionLearner(self.store, model, self.service)
        self.enterContext(patch.object(global_config.expression, "use_vector_expression", True))
        after = AsyncMock(return_value=True)
        before = AsyncMock(side_effect=[False, True])
        self.store.hooks.listeners["expression.learn.after_extract"].append(after)
        self.store.hooks.listeners["expression.learn.before_upsert"].append(before)
        with patch(
            "maibot.src.learners.expression_learner.check_expression_suitability", return_value=(True, "通过", None),
        ) as review:
            report = await learner.learn("A", [source])
        review.assert_awaited_once_with(model, "告别", "回聊")
        after.assert_awaited_once_with(session_id="A", items=[
            {"situation": "告别", "style": "来源无效", "source_id": "2"},
            {"situation": "告别", "style": "拜拜", "source_id": "1"},
            {"situation": "告别", "style": "回聊", "source_id": "1"},
        ])
        self.assertEqual([call.kwargs["item"]["style"] for call in before.await_args_list], ["拜拜", "回聊"])
        self.assertEqual((report.parsed, report.passed, report.rejected, report.written), (3, 2, 0, 1))
        self.assertEqual([item["style"] for item in self.store.get_recent_ai_review_logs("A")], ["回聊"])
        self.assertEqual([item["style"] for item in self.store.list_expressions("A")], ["回聊"])
        self.assertEqual(self.service.index.get_history_backfill_progress(index_path=self.service.index_path)["completed"], 1)

        model.return_value = json.dumps([{"situation": "告别", "style": "超额", "id": "1"}] * 21)
        report = await learner.learn("A", [source])
        self.assertTrue(report.over_limit)
        after.assert_awaited_with(session_id="A", items=[])
        self.assertEqual(before.await_count, 2)

    async def test_tool_image_is_turn_local(self) -> None:
        image = SimpleNamespace(type="image", data="iVBORw0KGgo=")
        tool = FunctionTool(name="draw", description="绘图", parameters={},
                            handler=AsyncMock(return_value=SimpleNamespace(content=[image])))
        context = MagicMock()
        context.get_config.return_value = {}
        settings = dict(plugin=SimpleNamespace(context=context), session_id="A", user_id="u",
                        event=SimpleNamespace(unified_msg_origin="A"),
                        tool_specs=[{"name": "draw"}], passive_replyer=False, host_tools={"draw": tool})
        turn = PlannerTurn(**settings)
        outcome = await turn.runtime.execute("draw", {}, "abc")
        self.assertIn("media_index=tool_result:abc:0", outcome["content"])
        self.assertNotIn(image.data, outcome["content"])
        ref = {"media_index": "tool_result:abc:0"}
        resolved = await turn.runtime.tool_ctx.resolve_reply_attachments({"attach_pic": [ref]})
        self.assertEqual(resolved.images, ["base64://" + image.data])
        with self.assertRaises(ValueError):
            await PlannerTurn(**settings).runtime.tool_ctx.resolve_reply_attachments({"attach_pic": [ref]})

    def test_trace_host_stages_require_matching_session(self) -> None:
        plugin = SimpleNamespace(data_dir=self.root)
        store = PlannerTraceStore(self.root)
        trace = store.begin_trace("A", "provider", "prompt", [], [])
        for chat, stage in (("A", "request"), ("B", "wrong"), ("A", "sent")):
            MaiBot._record_host_stage(plugin, trace["trace_id"], chat, stage, {})
        stages = store.read_trace(trace["trace_id"])["host_stages"]
        self.assertEqual([row["stage"] for row in stages], ["request", "sent"])

    async def test_planner_history_pair_reset_and_image(self) -> None:
        module = "maibot.src.maisaka.context."
        self.enterContext(patch(module + "planner_history.get_instance_root", return_value=self.root))
        history = [{"role": "user", "content": [
            {"type": "text", "text": "[图片]"}, {"type": "text", "text": MESSAGE_ID_PREFIX + "m"},
        ]}]
        self.enterContext(patch("maibot.astrbot_compat.core.history_compressor.load_history", new=AsyncMock(return_value=history)))
        self.enterContext(patch("maibot.src.chat.image_system.image_manager.ImageManager.get_cached_image_description", return_value="一只猫"))
        exchange = [{"role": "assistant", "tool_calls": [{"id": "x", "function": {"name": "query"}}]},
                    {"role": "tool", "tool_call_id": "x", "content": "结果"}]
        planner_history("A", anchor="m", images=["digest"], paths=["2"])
        with closing(sqlite3.connect(self.root / "planner_history.sqlite3")) as db, db:
            db.execute("INSERT INTO planner_history(session,anchor,kind,payload) VALUES (?,?,?,?)",
                       ("A", "m", "tools", json.dumps(exchange)))
        targets = {}
        messages, _, _ = await build_decision_context(None, "A", "system", "bot", 20, [], history_targets=targets)
        self.assertEqual(targets["m"]["image_hashes"], ["digest"])
        self.assertEqual(targets["m"]["image_paths"], ["2"])
        self.assertNotIn("_maibot_message_id", str(messages))
        self.assertIn("一只猫", str(messages))
        self.assertNotIn("一只猫", str(history))
        self.assertEqual([m["role"] for m in messages], ["system", "user", "user"])
        tools = {"m": exchange, "stale": exchange}
        messages, _, _ = await build_decision_context(None, "A", "system", "bot", 20, [], 0, tool_history=tools)
        self.assertEqual([m["role"] for m in messages][1:4], ["user", "assistant", "tool"])
        self.assertEqual(tools, {"m": exchange})
        self.assertFalse(planner_history("B", active=["m"]))
        self.assertFalse(planner_history("A", active=[]))
        self.assertFalse(planner_history("A", active=["m"]))
        turn = PlannerTurn(plugin=None, session_id="A", user_id="u", tool_specs=[], passive_replyer=False)
        with self.assertRaisesRegex(ValueError, "没有找到工具媒体"):
            await resolve_context_image(turn, "tool_result:x:0")

    async def test_tool_media_index_selects_exactly_one_image(self) -> None:
        turn = PlannerTurn(plugin=None, session_id="A", user_id="u", tool_specs=[], passive_replyer=False)
        key = "tool_result:x:1"
        turn.tool_media[key] = "image"
        self.assertEqual(await resolve_context_image(turn, key), "image")
        for index in (1, -1, True, False, "0", 0.0, None):
            with self.subTest(index=index), self.assertRaises(ValueError):
                await turn.runtime.tool_ctx.resolve_reply_attachments({"attach_pic": {"media_index": key, "index": index}})
        for source in ("", "  ", None, 7):
            with self.subTest(source=source), self.assertRaisesRegex(ValueError, "msg_id 或 media_index"):
                await resolve_context_image(turn, source)

    def test_chat_prompt_scope_and_compound_target(self) -> None:
        with patch.object(config, "global_config", GlobalConfig()):
            snapshot = config.reload({"features_chat_prompts": [
                "* | 通用", "123 | 数字", "Mock:GroupMessage:a:123 | 左|右", "Mock:FriendMessage:a:123 | 私聊",
            ]})
        with patch.object(global_config, "chat", snapshot.chat):
            self.assertEqual(ChatConfigUtils.get_chat_prompts_for_chat("Mock:GroupMessage:123"), ["通用", "数字"])
            self.assertEqual(ChatConfigUtils.get_chat_prompts_for_chat("Mock:GroupMessage:a:123"), ["通用", "左|右"])
            self.assertEqual(ChatConfigUtils.get_chat_prompts_for_chat("Mock:FriendMessage:a:123"), ["通用", "私聊"])
            self.assertEqual(ChatConfigUtils.get_chat_prompts_for_chat("Other:GroupMessage:a:123"), ["通用"])

    def test_talk_rule_uses_only_active_group(self) -> None:
        groups = TalkRuleGroups(active_group="B", groups=[
            TalkRuleGroup("A", [TalkRulesItem(platform="Mock", item_id="1", value=0.1)]),
            TalkRuleGroup("B", [TalkRulesItem(value=0.2), TalkRulesItem(platform="Mock", value=0.3),
                                TalkRulesItem(platform="Mock", item_id="1", value=0.4)]),
        ])
        with patch.object(global_config.chat.reply_timing, "talk_rule_groups", groups):
            self.assertEqual(ChatConfigUtils.get_talk_value("Mock:GroupMessage:1"), 0.4)
            self.assertEqual(ChatConfigUtils.get_talk_value("Mock:GroupMessage:2"), 0.3)
            self.assertEqual(ChatConfigUtils.get_talk_value("other:GroupMessage:2"), 0.2)
        with self.assertRaises(ValueError):
            TalkRuleGroups(active_group="absent")

    async def test_named_hook_aggregation_and_abort_reason(self) -> None:
        hooks = FeatureHooks()
        hooks.register_hook_spec(HookSpec(name="probe", parameters_schema={"v": {"type": "integer"}}))
        abort = AsyncMock(return_value=HookHandlerExecutionResult(
            handler_name="abc.stop", plugin_id="abc", action="abort", custom_result={"reason": " skip "},
        ))
        skipped = AsyncMock()
        hooks.listeners["probe"].extend([AsyncMock(return_value={"v": 2}), abort, skipped])
        result = await hooks.invoke_hook(" probe ", v=1)
        abort.assert_awaited_once_with(v=2)
        skipped.assert_not_awaited()
        self.assertEqual(result.custom_results, [{"reason": " skip "}])
        with self.assertRaises(HookAbortedError) as ctx:
            result.raise_if_aborted()
        self.assertEqual(ctx.exception.to_dict(), {"hook_name": "probe", "handler_name": "abc.stop", "reason": "skip"})

    def test_jargon_source_uses_original_identity(self) -> None:
        message = SessionMessage(platform="adapter", session_id="A", message_id="m", message_info=MessageInfo(UserInfo("1", "甲")))
        item = JargonLearningSourceItem(message, '<message id="8" user="乙">真实内容')
        self.assertEqual(JargonLearner._build_learning_source_content(2, item), '<message id="2" user="甲">\n真实内容')

    async def test_fact_reverification_resumes_and_commits_progress(self) -> None:
        folder = self.root / "a-memorix"
        folder.mkdir()
        state = folder / "person_fact_classification_cursor.json"
        state.write_text('{"cursor":"claim-9","processed_total":9,"promoted_total":2}', encoding="utf-8")
        service = SimpleNamespace(plugin=SimpleNamespace(data_dir=self.root))
        writer = PersonFactWritebackService(service)

        async def batch(*args, **kwargs):
            writer._stopping = True
            return {"processed": 5, "promoted": 1, "next_cursor": "claim-14", "has_more": True}

        module = "maibot.src.services.memory_flow_service"
        with (
            patch.object(global_config.a_memorix.integration, "person_fact_writeback_enabled", True),
            patch(module + ".asyncio.sleep", new_callable=AsyncMock),
            patch(module + ".reclassify_historical_person_facts", side_effect=batch) as classify,
        ):
            await writer._historical_reclassify_loop()
        classify.assert_awaited_once_with(service, cursor="claim-9", limit=50)
        progress = json.loads(state.read_text(encoding="utf-8"))
        self.assertEqual((progress["cursor"], progress["processed_total"], progress["promoted_total"]), ("claim-14", 14, 3))
        self.assertFalse(state.with_suffix(".json.tmp").exists())

    def test_existing_fact_evidence_keeps_session_during_schema_upgrade(self) -> None:
        folder = self.root / "a-memorix"
        folder.mkdir()
        with closing(sqlite3.connect(folder / "pending.sqlite3")) as db, db:
            db.execute("""CREATE TABLE person_fact_messages (
                session_id TEXT, message_id TEXT, sender_id TEXT, sender_name TEXT, body TEXT,
                PRIMARY KEY(session_id, message_id))""")
            db.execute("INSERT INTO person_fact_messages VALUES ('A','old','1','甲','正文')")
        writer = PersonFactWritebackService(SimpleNamespace(plugin=SimpleNamespace(data_dir=self.root, memory_scope=MagicMock())))
        old, = writer.evidence_window("A", "old")
        self.assertEqual((old.session_id, old.platform, old.processed_plain_text), ("A", "", "正文"))
        message = SessionMessage(platform="adapter", session_id="A", message_id="m", message_info=MessageInfo(UserInfo("1", "甲")))
        writer.evidence_window("A", "m", message, "新正文")
        new = writer.evidence_window("A", "m")[-1]
        self.assertEqual((new.session_id, new.platform, new.processed_plain_text), ("A", "adapter", "新正文"))

    async def test_fact_history_three_sources_no_future(self) -> None:
        (self.root / "a-memorix").mkdir()
        scope = SimpleNamespace(allowed=lambda chat, user: user != "blocked")
        service = SimpleNamespace(plugin=SimpleNamespace(data_dir=self.root, memory_scope=scope))
        first = PersonFactWritebackService(service)
        for i in range(12):
            uid = "blocked" if i == 8 else "other" if i == 9 else "user"
            message = SessionMessage(message_id=str(i), message_info=MessageInfo(UserInfo(uid, "同名")))
            first.evidence_window("A", str(i), message, f"我喜欢运动{i}")
        writer = PersonFactWritebackService(service)
        self.assertFalse(writer.evidence_window("B", "10"))
        with patch.object(global_config.a_memorix.plugin, "enabled", True):
            await writer.enqueue(session_id="A", group_id="group", reply_text="你常去哪里运动呢",
                                 batch=[{"message_id": "10", "sender_id": "user", "_fact_text": "我喜欢运动10"}], reply_to="10")
        evidence = writer._queue.get_nowait()[-1]
        self.assertEqual([m.message_id for m in evidence.target_messages], ["10", "7", "6"])
        self.assertEqual([m.message_id for m in evidence.context_messages], ["4", "5", "6", "7", "9", "10"])

    async def test_tool_result_media_messages_constructed_and_appended(self) -> None:
        import asyncio
        from maibot.src.llm_models.payload_content.tool_option import ToolCall
        from maibot.src.maisaka.context.messages import ToolResultMediaMessage
        from maibot.src.maisaka.reasoning_engine import MaisakaReasoningEngine

        image = SimpleNamespace(type="image", data="iVBORw0KGgo=", mimeType="image/png", name="chart.png")
        tool = FunctionTool(
            name="draw",
            description="绘图",
            parameters={},
            handler=AsyncMock(return_value=SimpleNamespace(content=[image])),
        )
        context = MagicMock()
        context.get_config.return_value = {}
        image_manager = MagicMock()
        image_manager.get_image_description = AsyncMock(return_value="柱状图")
        plugin = SimpleNamespace(context=context, image_manager=image_manager)
        turn = PlannerTurn(
            plugin=plugin,
            session_id="Mock:GroupMessage:A",
            user_id="u",
            event=SimpleNamespace(unified_msg_origin="Mock:GroupMessage:A"),
            tool_specs=[{"name": "draw"}],
            passive_replyer=False,
            host_tools={"draw": tool},
        )
        outcome = await turn.runtime.execute("draw", {}, "call-1")
        self.assertTrue(outcome["success"])
        exec_result = turn.tool_execution_results["call-1"]
        engine = MaisakaReasoningEngine(context=context, plugin=plugin)
        tool_call = ToolCall(call_id="call-1", func_name="draw", args={})
        contexts: list[dict] = []
        media_messages = engine._append_tool_result_media_messages(turn, tool_call, exec_result, contexts)
        self.assertEqual(len(media_messages), 1)
        self.assertIsInstance(media_messages[0], ToolResultMediaMessage)
        self.assertEqual(media_messages[0].tool_call_id, "call-1")
        self.assertEqual(media_messages[0].message_id, "tool_result:call-1:0")
        self.assertEqual(len(turn.tool_media_messages), 1)
        self.assertEqual(len(contexts), 1)
        self.assertIn('<tool_result_media msg_id="tool_result:call-1:0" />', contexts[0]["content"])
        self.assertIn("[图片]", contexts[0]["content"])
        history_content = engine._build_tool_result_history_content(tool_call, exec_result)
        self.assertIn("<tool_result_media_list>", history_content)
        self.assertIn('msg_id="tool_result:call-1:0"', history_content)
        await asyncio.sleep(0)
        image_manager.get_image_description.assert_awaited_once()
        avail = engine._build_tool_availability_context(turn)
        exec_ctx = engine._build_tool_execution_context(turn, "先画图")
        self.assertTrue(avail.is_group_chat)
        self.assertEqual(exec_ctx.reasoning, "先画图")

