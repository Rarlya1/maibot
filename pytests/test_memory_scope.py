"""真实 SDK、SQLite 和管理 API 的跨会话同文回归测试。"""

from astrbot.api.star import StarTools
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import AsyncMock, MagicMock, patch
from werkzeug.datastructures import MultiDict
import re

from maibot.astrbot_compat.core import page_api
from maibot.astrbot_compat.core.planner_tools import PlannerTurn, build_specs
from maibot.main import MaiBot
from maibot.src.A_memorix.core.runtime.services.search_hit_processing_service import MemorySearchHitProcessingService
from maibot.src.A_memorix.core.utils.matcher import AhoCorasick
from maibot.src.A_memorix.core.utils.summary_identity import observe_identity
from maibot.src.config.config import global_config
from maibot.src.core.tooling import ToolExecutionResult, ToolInvocation, ToolSpec
from maibot.src.maisaka.builtin_tool import get_query_memory_tool_spec, memory_result_preview
from maibot.src.maisaka.builtin_tool.query_memory import REPLYER_MEMORY_REFERENCE_MARKER, handle_tool as handle_query_memory
from maibot.src.maisaka.tool_result_store import ToolResultStore
from maibot.src.services import sharing_group_service
from maibot.src.services.memory_service import MemoryHit, MemorySearchResult


GROUP = "Mock:GroupMessage:A"
PRIVATE = "Mock:FriendMessage:B"
OTHER = "Mock:GroupMessage:C"
TEXT = "周五去杭州游泳"
SECRET = "私聊独有的厦门行程"


class EntityMatcherTest(TestCase):
    def test_native_and_python_entity_matches_include_overlaps(self) -> None:
        native = AhoCorasick(native_min_patterns=3)
        python = AhoCorasick(native_min_patterns=4)
        for matcher in (native, python):
            for pattern in ("上海", "上海市", "海市"):
                matcher.add_pattern(pattern)
            matcher.build()
            self.assertCountEqual(matcher.search("上海市"), [(1, "上海"), (2, "上海市"), (2, "海市")])
            self.assertEqual(matcher.find_all("上海市上海"), {"上海": 2, "上海市": 1, "海市": 1})
        self.assertIsNotNone(native._native_matcher)
        self.assertIsNone(python._native_matcher)


class MemoryScopeTest(IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        directory = self.enterContext(TemporaryDirectory())
        self.enterContext(patch.object(StarTools, "get_data_dir", return_value=directory))
        context = MagicMock()
        context.get_using_provider.return_value = None
        context.get_all_embedding_providers.return_value = []
        self.plugin = MaiBot(context, {"webui_config": {"memory_shared_enabled": False, "memory_shared_groups": ""}})
        self.addAsyncCleanup(self.plugin.terminate)
        await self.plugin.on_astrbot_loaded()
        self.service = self.plugin.memory_service
        self.kernel = await self.service.get_kernel()
        self.store = self.kernel.metadata_store
        self.api = page_api.PageApi(self.plugin)
        self.request = SimpleNamespace(query=MultiDict(), json=AsyncMock())
        self.enterContext(patch.object(page_api, "request", self.request))
        self.enterContext(patch.object(page_api, "json_response", side_effect=lambda data: data))
        self.enterContext(patch.object(page_api, "error_response", side_effect=lambda error: {"error": error}))
        for chat, tag in ((PRIVATE, "私聊标签"), (GROUP, "群聊标签")):
            result = await self.service.ingest_summary(external_id=chat, chat_id=chat, text=TEXT, tags=[tag])
            self.assertTrue(result.success, result.detail)
        self.key = self.store.get_external_memory_ref(GROUP)["paragraph_hash"]
        self.assertEqual(self.key, self.store.get_external_memory_ref(PRIVATE)["paragraph_hash"])

    async def test_filter_exact_targets_and_registered_session(self) -> None:
        scope = self.plugin.memory_scope
        scope.config.update(memory_filter_enabled=True, memory_filter_mode="whitelist", memory_filter_chats="group:12")
        self.assertTrue(scope.allowed("Mock:GroupMessage:12"))
        self.assertFalse(scope.allowed("Mock:GroupMessage:123"))
        self.assertFalse(scope.allowed("Mock:FriendMessage:12"))
        scope.config["memory_filter_chats"] = f"{PRIVATE}\nuser:42\nprivate:43"
        self.assertTrue(scope.allowed(PRIVATE))
        self.assertTrue(scope.allowed(GROUP, "42"))
        self.assertTrue(scope.allowed(GROUP, "43"))
        scope.config["memory_filter_chats"] = ""
        self.assertFalse(scope.allowed(GROUP))
        scope.config["memory_filter_mode"] = "blacklist"
        self.assertTrue(scope.allowed(GROUP))
        resolve = MemorySearchHitProcessingService._retrieval_filter_context
        with patch.object(self.plugin.chat_manager, "get_existing_session_by_session_id") as lookup:
            lookup.return_value = SimpleNamespace(group_id="real", user_id=None)
            self.assertEqual(resolve(kind="chat_summary", stream_id=GROUP)["group_id"], "real")
            lookup.return_value = None
            self.assertEqual(resolve(kind="chat_summary", stream_id=PRIVATE)["user_id"], "B")

    async def test_memory_admin_requires_confirmation(self) -> None:
        for action in (
            "rebuild_all_vectors", "retract", "restore", "rollback", "delete_vector_space",
            "retry_image_jobs", "discard_image_jobs",
        ):
            self.request.json.return_value = {"action": action}
            self.assertIn("error", await self.api.memory_admin())
        for action in ("facts", "feedback", "runtime", "image_jobs"):
            self.request.json.return_value = {"action": action}
            self.assertNotIn("error", await self.api.memory_admin())
        self.request.json.return_value = {"action": "preview"}
        with patch.object(self.service, "runtime_admin", return_value={"success": True}) as admin:
            await self.api.memory_admin()
            admin.assert_awaited_once_with(action="rebuild_all_vectors", dry_run=True)

    async def test_search_episode_and_aggregate(self) -> None:
        private = await self.service.ingest_summary(external_id="private", chat_id=PRIVATE, text=SECRET)
        for evidence in ([self.key, private.stored_ids[0]], [self.key]):
            episode = self.store.upsert_episode({
                "source": f"chat_summary:{PRIVATE}", "title": TEXT, "summary": SECRET, "evidence_ids": evidence,
            })
            self.store.bind_episode_paragraphs(episode["episode_id"], evidence)
        for chat, tag in ((PRIVATE, "私聊标签"), (GROUP, "群聊标签")):
            result = await self.service.search("杭州游泳", chat_id=chat)
            self.assertTrue(result.success, result.error)
            hit = next(item for item in result.hits if item.hash_value == self.key)
            self.assertEqual(hit.metadata["tags"], [tag])
            self.assertEqual(hit.metadata["chat_id"], chat)
        for mode in ("search", "episode", "aggregate"):
            result = await self.service.search("杭州游泳", mode=mode, chat_id=GROUP)
            self.assertTrue(result.success, result.error)
            self.assertNotIn(SECRET, str(result.to_dict()))
            self.assertNotIn(PRIVATE, str(result.to_dict()))
            self.assertFalse((await self.service.search("杭州游泳", mode=mode, chat_id=OTHER)).hits)
        result = await self.service.search("杭州游泳", mode="episode", chat_id=PRIVATE)
        self.assertIn(SECRET, str(result.to_dict()))
        self.plugin.memory_config["memory_shared_groups"] = f"{PRIVATE},{GROUP}"
        await self.plugin.memory_flow.start()
        result = await self.service.search("杭州游泳", mode="episode", chat_id=GROUP)
        self.assertIn(SECRET, str(result.to_dict()))

    async def test_database_sharing_groups_and_revision_conflicts(self) -> None:
        scope = self.plugin.memory_scope
        self.plugin.memory_config["memory_shared_groups"] = f"{PRIVATE}，{GROUP}\n{GROUP},{OTHER}"
        await self.plugin.memory_flow.start()
        self.assertEqual(scope.search_chat_ids(PRIVATE), sorted([PRIVATE, GROUP]))
        self.assertEqual(scope.search_chat_ids(GROUP), sorted([PRIVATE, GROUP, OTHER]))
        groups = (await self.api.list_groups())["data"]
        await self.plugin.memory_flow.start()
        self.assertEqual(groups, (await self.api.list_groups())["data"])
        self.assertEqual(len(groups), 2)
        self.request.json.return_value = {
            "name": "选定平台的群", "color": "#39845A", "capabilities": {"memory": True},
            "rules": [{"platform": "Mock", "item_id": "*", "rule_type": "group"}],
            "member_ids": ["Mock:FriendMessage:Y"],
        }
        saved = await self.api.save_group()
        self.assertIn("Mock:FriendMessage:Y", scope.search_chat_ids(GROUP))
        self.assertNotIn("Mock:FriendMessage:Y", scope.search_chat_ids(PRIVATE))
        self.request.json.return_value.update(revision=saved["revision"], enabled=False)
        updated = await self.api.save_group(saved["id"])
        self.assertNotIn("Mock:FriendMessage:Y", scope.search_chat_ids(GROUP))
        self.assertIn("error", await self.api.save_group(saved["id"]))
        self.plugin.memory_config["memory_shared_groups"] = ""
        await self.plugin.memory_flow.start()
        self.assertEqual(scope.search_chat_ids(GROUP), [GROUP])
        self.assertEqual(sharing_group_service.list_groups(), [updated])
        self.request.query = MultiDict({"revision": saved["revision"]})
        self.assertIn("error", await self.api.delete_group(saved["id"]))
        self.request.query = MultiDict({"revision": updated["revision"]})
        self.assertTrue((await self.api.delete_group(saved["id"]))["success"])
        self.assertEqual(sharing_group_service.list_groups(), [])

    async def test_chat_memory_migration_preserves_scoped_evidence_and_restores(self) -> None:
        migrate = self.service.chat_migration
        await self.service.ingest_summary(external_id="private", chat_id=PRIVATE, text=SECRET)
        query = "SELECT hash, source, metadata FROM paragraphs ORDER BY hash"
        before = self.store.query(query)
        preview = await migrate(action="snapshot", source=GROUP, target=PRIVATE)
        self.assertEqual(preview["counts"]["target"], 2)
        result = await migrate(action="apply", job_id="copy", source=GROUP, target=PRIVATE, expected=preview["fingerprint"])
        self.assertTrue(result["success"])
        self.assertEqual(set(await self.service.chat_ids()), {GROUP, PRIVATE})
        for chat in (GROUP, PRIVATE):
            hits = (await self.service.search("杭州游泳", chat_id=chat)).hits
            hit = next(item for item in hits if item.hash_value == self.key)
            self.assertEqual(hit.metadata["tags"], ["群聊标签"])
            self.assertEqual(hit.metadata["chat_id"], chat)
        self.assertFalse((await self.service.search("厦门", chat_id=PRIVATE)).hits)
        self.assertTrue((await migrate(action="restore", job_id="copy"))["success"])
        self.assertEqual(self.store.query(query), before)

    async def test_chat_memory_migration_rejects_stale_or_invalid_preview(self) -> None:
        migrate = self.service.chat_migration
        with self.assertRaisesRegex(ValueError, "不同"):
            await migrate(action="snapshot", source=GROUP, target=GROUP)
        with self.assertRaisesRegex(ValueError, "未知记忆迁移"):
            await migrate(action="delete")
        preview = await migrate(action="snapshot", source=OTHER, target=PRIVATE)
        await self.service.ingest_summary(external_id="private", chat_id=PRIVATE, text=SECRET)
        with self.assertRaisesRegex(ValueError, "记忆已变化"):
            await migrate(action="apply", job_id="stale", source=OTHER, target=PRIVATE, expected=preview["fingerprint"])
        self.assertEqual(set(await self.service.chat_ids()), {GROUP, PRIVATE})

    async def test_scoped_delete_and_restore(self) -> None:
        self.assertEqual(set(await self.service.chat_ids()), {GROUP, PRIVATE})
        for owner in (GROUP, PRIVATE):
            self.request.query = MultiDict({"chat_id": owner})
            page = await self.api.list_paragraphs()
            self.assertEqual([p["hash"] for p in page["items"]], [self.key])
            sources = await self.api.list_memory_sources()
            self.assertEqual(sources["items"][0]["source"], f"chat_summary:{owner}")
        preview = await self.kernel.memory_delete_admin(action="preview", mode="paragraph", selector={"hashes": [self.key]})
        self.assertFalse(preview["success"])
        for owner in ("", OTHER):
            self.request.json.return_value = {"hashes": [self.key], "chat_id": owner}
            self.assertIn("error", await self.api.delete_memory())
        for owner, other in ((PRIVATE, GROUP), (GROUP, PRIVATE)):
            self.request.json.return_value = {"hashes": [self.key], "chat_id": owner}
            result = await self.api.delete_memory()
            self.assertEqual(result["removed"], 1)
            self.assertIsNone(self.store.get_external_memory_ref(owner))
            self.assertIsNotNone(self.store.get_external_memory_ref(other))
            self.assertFalse((await self.service.search("杭州游泳", chat_id=owner)).hits)
            self.assertTrue((await self.service.search("杭州游泳", chat_id=other)).hits)
            self.assertEqual(await self.service.chat_ids(), [other])
            restored = await self.kernel.memory_delete_admin(action="restore", operation_id=result["operation_id"])
            self.assertTrue(restored["success"], restored)
            self.assertEqual(set(await self.service.chat_ids()), {GROUP, PRIVATE})

    async def test_profile_correction_respects_chat_ownership(self) -> None:
        private = await self.service.ingest_summary(external_id="secret", chat_id=PRIVATE, text=SECRET)
        profile = {"success": True, "evidence_ids": [self.key, private.stored_ids[0]]}
        self.request.query = MultiDict({"chat_id": GROUP})
        self.request.json.return_value = {
            "chat_id": GROUP, "evidence_type": "chat_summary", "hash": self.key, "refresh": False,
        }
        with patch.object(self.kernel, "_query_person_profile_with_feedback_refresh", return_value=profile):
            page = await self.api.profile_evidence("11")
            self.assertEqual(page["evidence_count"], 1)
            self.assertNotIn(PRIVATE, str(page))
            self.assertNotIn(SECRET, str(page))
            evidence = await self.kernel.get_person_profile(person_id="11", chat_id=GROUP)
            self.assertEqual(len(evidence["evidence"]), 1)
            self.assertNotIn(PRIVATE, str(evidence))
            self.assertNotIn(SECRET, str(evidence))
            result = await self.api.correct_profile_evidence("11")
        self.assertTrue(result["success"], result)
        self.assertNotIn(PRIVATE, str(result["evidence"]))
        self.assertEqual(await self.service.chat_ids(), [PRIVATE])
        self.assertIsNotNone(self.store.get_external_memory_ref(PRIVATE))
        self.assertIsNone(self.store.get_external_memory_ref(GROUP))

    async def test_image_links_and_facts_follow_their_owner(self) -> None:
        occurrences = {}
        claims = {}
        with self.store.transaction(immediate=True) as conn:
            asset = self.store.upsert_image_asset(
                content_hash="picture", storage_key="a.png", mime_type="image/png", byte_size=4, width=1, height=1, conn=conn,
            )
            for owner in (GROUP, PRIVATE):
                occurrence = self.store.upsert_image_occurrence(
                    asset_id=asset["asset_id"], external_ref=owner, source_kind="chat", scope_type="chat",
                    chat_id=owner, conn=conn,
                )
                occurrences[owner] = occurrence["occurrence_id"]
                self.store.upsert_image_memory_link(
                    occurrence_id=occurrences[owner], target_type="paragraph", target_id=self.key,
                    link_kind="evidence", evidence={}, conn=conn,
                )
                claim = self.store.upsert_fact_claim(
                    scope_type="chat", scope_id=owner, fact_key="travel", value_text=TEXT,
                    evidence_type="paragraph", evidence_id=self.key,
                )
                claims[owner] = claim["claim_id"]
        self.request.json.return_value = {"hashes": [self.key], "chat_id": GROUP}
        deleted = await self.api.delete_memory()
        self.assertEqual(self.store.list_image_memory_links([occurrences[GROUP]]), [])
        self.assertEqual(len(self.store.list_image_memory_links([occurrences[PRIVATE]])), 1)
        self.assertEqual(self.store.get_fact_claim(claims[GROUP])["status"], "retracted")
        self.assertEqual(self.store.get_fact_claim(claims[PRIVATE])["status"], "active")
        restored = await self.kernel.memory_delete_admin(action="restore", operation_id=deleted["operation_id"])
        self.assertTrue(restored["success"], restored)
        self.assertEqual(len(self.store.list_image_memory_links(list(occurrences.values()))), 2)
        for claim_id in claims.values():
            self.assertEqual(self.store.get_fact_claim(claim_id)["status"], "active")
            self.assertEqual(self.store.get_fact_evidence(claim_id)[0]["evidence_id"], self.key)
        for owner in (GROUP, PRIVATE):
            self.request.json.return_value = {"hashes": [self.key], "chat_id": owner}
            self.assertEqual((await self.api.delete_memory())["removed"], 1)
        self.assertEqual(self.store.list_image_memory_links(list(occurrences.values())), [])

    async def test_mixed_delete_keeps_private_evidence_and_last_owner_can_delete(self) -> None:
        claims = {}
        for chat in (PRIVATE, GROUP):
            claim = self.store.upsert_fact_claim(
                scope_type="chat", scope_id=chat, fact_key="travel", value_text=TEXT,
                evidence_type="paragraph", evidence_id=self.key,
            )
            claims[chat] = claim["claim_id"]
        single = await self.service.ingest_summary(external_id="group-only", chat_id=GROUP, text="计划周一一起吃饭")
        self.request.json.return_value = {"hashes": [single.stored_ids[0], self.key], "chat_id": GROUP}
        result = await self.api.delete_memory()
        self.assertEqual(result["removed"], 2)
        self.assertEqual(self.store.get_fact_claim(claims[GROUP])["status"], "retracted")
        self.assertEqual(self.store.get_fact_claim(claims[PRIVATE])["status"], "active")
        self.assertEqual(self.store.get_chat_summary_history(GROUP), [])
        self.assertEqual(self.store.get_chat_summary_history(PRIVATE)[0]["metadata"]["tags"], ["私聊标签"])
        self.request.json.return_value = {"hashes": [self.key], "chat_id": PRIVATE}
        self.assertEqual((await self.api.delete_memory())["removed"], 1)
        self.assertEqual(await self.service.chat_ids(), [])
        result = await self.service.ingest_summary(external_id="other", chat_id=OTHER, text=TEXT, time_start=1234.0)
        self.assertTrue(result.success, result.detail)
        self.assertEqual(await self.service.chat_ids(), [OTHER])
        row = self.store.get_paragraph(self.key)
        self.assertEqual(row["event_time_start"], 1234.0)
        self.assertNotIn(PRIVATE, str(row["metadata"]))

    async def test_legacy_shared_metadata_is_not_attributed_to_either_chat(self) -> None:
        self.store.update_paragraph_metadata(self.key, {
            "chat_id": PRIVATE, "chat_ids": [GROUP, PRIVATE], "tags": ["未经确认的标签"],
        }, merge=False)
        for owner in (GROUP, PRIVATE):
            result = await self.service.search("杭州游泳", chat_id=owner)
            self.assertTrue(result.hits)
            self.assertNotIn("未经确认的标签", str(result.to_dict()))
            self.request.query = MultiDict({"chat_id": owner})
            self.assertEqual((await self.api.list_paragraphs())["items"][0]["chat_id"], owner)
        self.request.json.return_value = {"hashes": [self.key]}
        self.assertIn("error", await self.api.delete_memory())

    async def test_repeated_graph_writes_keep_each_contribution_and_protect_shared_edges(self) -> None:
        for owner, place in ((GROUP, "青岛"), (GROUP, "大连"), (PRIVATE, "大连")):
            result = await self.service.ingest_text(
                external_id=f"trip:{owner}:{place}", chat_id=owner, source_type="tool", text="周末看海",
                entities=[place], relations=[{"subject": "周末", "predicate": "计划前往", "object": place}],
            )
            self.assertTrue(result.success, result.detail)
        self.request.query = MultiDict({"chat_id": GROUP})
        graph = await self.api.get_memory_graph()
        self.assertEqual({r["object"] for r in graph["items"]}, {"青岛", "大连"})
        shared = next(row["hash"] for row in graph["items"] if row["object"] == "大连")
        profile = {"success": True, "evidence_ids": [shared]}
        with patch.object(self.kernel, "_query_person_profile_with_feedback_refresh", return_value=profile):
            page = await self.api.profile_evidence("11")
            self.assertFalse(page["evidence"][0]["deletable"])
        result = await self.kernel.memory_delete_admin(
            action="execute", mode="relation", selector={"hashes": [shared], "chat_id": GROUP},
        )
        self.assertFalse(result["success"])
        self.request.query = MultiDict({"chat_id": PRIVATE})
        self.assertEqual([r["object"] for r in (await self.api.get_memory_graph())["items"]], ["大连"])

    async def test_shared_graph_and_episode_require_visible_evidence(self) -> None:
        for owner, place in ((GROUP, "广州"), (PRIVATE, "厦门")):
            result = await self.service.ingest_text(
                external_id=f"graph:{owner}", chat_id=owner, source_type="tool", text="年底旅行",
                entities=[place], relations=[{"subject": "年假", "predicate": "计划前往", "object": place}],
            )
            self.assertTrue(result.success, result.detail)
        self.request.query = MultiDict({"chat_id": GROUP})
        graph = await self.api.get_memory_graph()
        self.assertEqual([r["object"] for r in graph["items"]], ["广州"])
        search = await self.api.search_memory_records()
        self.assertNotIn("厦门", str(search["items"]))
        self.request.json.return_value = {"hashes": [graph["items"][0]["source_paragraph"]], "chat_id": GROUP}
        deleted = await self.api.delete_memory()
        self.assertFalse((await self.api.get_memory_graph())["items"])
        self.request.query = MultiDict({"chat_id": PRIVATE})
        self.assertEqual([r["object"] for r in (await self.api.get_memory_graph())["items"]], ["厦门"])
        restored = await self.kernel.memory_delete_admin(action="restore", operation_id=deleted["operation_id"])
        self.assertTrue(restored["success"], restored)
        self.request.query = MultiDict({"chat_id": GROUP})
        self.assertEqual([r["object"] for r in (await self.api.get_memory_graph())["items"]], ["广州"])
        own = await self.service.ingest_summary(external_id="private", chat_id=PRIVATE, text=SECRET)
        evidence = [self.key, own.stored_ids[0]]
        row = self.store.upsert_episode({
            "source": f"chat_summary:{GROUP}", "title": TEXT, "summary": SECRET, "evidence_ids": evidence,
        })
        self.store.bind_episode_paragraphs(row["episode_id"], evidence)
        self.assertFalse((await self.api.list_memory_episodes())["items"])
        for mode in ("episode", "aggregate"):
            result = await self.service.search("杭州游泳", mode=mode, chat_id=GROUP)
            self.assertTrue(result.success, result.error)
            self.assertNotIn(SECRET, str(result.to_dict()))

    async def test_planner_and_reply_without_embedding(self) -> None:
        await self.service.ingest_summary(external_id="private", chat_id=PRIVATE, text=SECRET)
        turn = PlannerTurn(
            plugin=self.plugin, session_id=GROUP, user_id="11", passive_replyer=False, tool_specs=build_specs(True, True),
        )
        result = await turn.runtime.execute("query_memory", {"query": "杭州游泳"})
        self.assertIn(TEXT, result["content"])
        self.assertNotIn(SECRET, result["content"])
        hits = await self.plugin._recall_for_reply(GROUP, "杭州游泳")
        self.assertIn(TEXT, [item.content for item in hits])
        self.assertNotIn(SECRET, [item.content for item in hits])
        self.assertEqual(await self.plugin._recall_for_reply(GROUP, "杭州游泳", hits), [])
        injector = self.plugin.heuristic_memory
        with patch.multiple(global_config.memory_tuning, heuristic_recall_enabled=True, heuristic_window_size=2), \
                patch("maibot.src.maisaka.memory.heuristic_injector.load_history", return_value=[
                    {"role": "user", "content": "杭州\n消息id：1"}, {"role": "assistant", "content": "游泳"},
                ]), patch.object(injector._impression_client, "generate_response",
                                 return_value=SimpleNamespace(response="杭州游泳")):
            impression = await injector.build_injection_message(GROUP)
        self.assertIn(TEXT, [item.content for item in impression])
        self.assertNotIn(SECRET, str(impression))
        self.assertNotIn(PRIVATE, str(impression))

    async def test_planner_does_not_rediscover_its_own_host_search_tool(self) -> None:
        self.enterContext(patch.object(global_config.planner_tools, "host_tools_enabled", True))
        manager = self.plugin.context.get_llm_tool_manager()
        for name, handler in (("search_memory", self.plugin.memory_tools.search_memory),
                              ("get_person_profile", self.plugin.memory_tools.get_person_profile)):
            manager.get_func.return_value = SimpleNamespace(handler=handler)
            guarded = SimpleNamespace(name=name, handler=None, active=True)
            manager.get_full_tool_set.return_value = SimpleNamespace(tools=[guarded])
            self.assertNotIn(name, self.plugin.decider._host_tools(None))
            manager.get_func.return_value = SimpleNamespace(handler=AsyncMock())
            self.assertIs(self.plugin.decider._host_tools(None)[name], guarded)

    async def test_upstream_memory_invocation_retains_structured_evidence_only_until_handover(self) -> None:
        spec = get_query_memory_tool_spec(enabled=False)
        self.assertIsInstance(spec, ToolSpec)
        self.assertFalse(spec.enabled)
        turn = PlannerTurn(
            plugin=self.plugin, session_id=GROUP, user_id="11", passive_replyer=False, tool_specs=build_specs(True, True),
        )
        self.assertEqual(turn.runtime.spec_of(spec.name)["parameters"], spec.parameters_schema)
        invocation = ToolInvocation(tool_name=spec.name, call_id="m1", arguments={"query": "游泳"}, session_id=GROUP)
        result = await handle_query_memory(turn.runtime.tool_ctx, invocation)
        self.assertIsInstance(result, ToolExecutionResult)
        self.assertTrue(result.success)
        self.assertEqual(result.structured_content["chat_id"], GROUP)
        self.assertEqual(result.structured_content["primary_hit_count"], len(result.structured_content["hits"]))
        self.assertTrue(result.metadata["memory_feedback_task"]["enabled"])
        self.assertIn(TEXT, result.metadata["replyer_memory_reference"])
        self.assertNotIn(REPLYER_MEMORY_REFERENCE_MARKER, result.get_history_content())
        failed = await turn.runtime.execute(spec.name, {"mode": "unknown"})
        self.assertFalse(failed["success"])
        self.assertIn("不支持的检索模式", failed["content"])
        self.assertFalse(turn.runtime.pending_effects)

    async def test_query_memory_resolves_bound_person_before_ranking(self) -> None:
        for chat, uid, text in ((GROUP, "11", "杭州游泳甲队"), (GROUP, "22", "杭州游泳乙队"), (PRIVATE, "11", SECRET)):
            identity = observe_identity(self.store, platform=chat, user_id=uid, aliases=["阿明", "选手" + uid])
            written = await self.service.ingest_text(
                external_id=chat + uid, source_type="chat_summary", chat_id=chat, text=text,
                person_ids=[identity["person_id"]], timestamp=1735711200,
            )
            self.assertTrue(written.success, written.detail)
        turn = PlannerTurn(
            plugin=self.plugin, session_id=GROUP, user_id="11", passive_replyer=False, tool_specs=build_specs(True, True),
        )
        ambiguous = await turn.runtime.execute("query_memory", {"query": "游泳", "person_name": "阿明"})
        self.assertIn("无法唯一确认", ambiguous["content"])
        for params in ({"query": "杭州游泳", "person_name": "选手11"},
                       {"mode": "time", "time_start": "2024-12-31", "time_end": "2025/01/02", "person_name": "11"}):
            result = await turn.runtime.execute("query_memory", params)
            self.assertIn("甲队", result["content"])
            self.assertNotIn("乙队", result["content"])
            self.assertNotIn(SECRET, result["content"])
            self.assertNotIn("未命中", result["content"])
        outside = await self.service.search("厦门行程", chat_id=GROUP, person_id=identity["person_id"])
        self.assertTrue(outside.success, outside.error)
        self.assertNotIn(SECRET, str(outside.hits))
        self.plugin.memory_config["memory_shared_enabled"] = True
        await self.plugin.memory_flow.start()
        bound = await self.service.search("厦门行程", chat_id=GROUP, person_id=identity["person_id"])
        self.assertIn(SECRET, str(bound.hits))
        self.assertNotIn("乙队", str(bound.hits))
        shared = await turn.runtime.execute("query_memory", {"query": "厦门行程"})
        self.assertIn("[其他私聊] " + SECRET, shared["content"])
        self.assertNotIn(PRIVATE, shared["content"])
        self.assertIn("[其他私聊]", shared["replyer_memory_reference"])
        self.assertNotIn(PRIVATE, shared["replyer_memory_reference"])
        turn = PlannerTurn(
            plugin=self.plugin, session_id=PRIVATE, user_id="11", passive_replyer=False, tool_specs=build_specs(True, True),
        )
        own = await turn.runtime.execute("query_memory", {"mode": "time", "time_start": "2024-12-31"})
        self.assertIn(SECRET, own["content"])
        self.assertNotIn(TEXT, own["content"])

    async def test_query_memory_only_expands_unfiltered_misses(self) -> None:
        observe_identity(self.store, platform=GROUP, user_id="11", aliases=["甲"])
        turn = PlannerTurn(
            plugin=self.plugin, session_id=GROUP, user_id="11", passive_replyer=False, tool_specs=build_specs(True, True),
        )
        params = {"query": "游泳", "mode": "time", "person_name": "甲", "time_start": "2025-01-01"}
        with patch.object(self.service, "search", side_effect=[MemorySearchResult(), MemorySearchResult(hits=[MemoryHit(TEXT)])]) as search:
            result = await turn.runtime.execute("query_memory", params)
            self.assertIn("不限定人物和时间", result["content"])
            self.assertIn("不限定人物和时间", result["replyer_memory_reference"])
            self.assertIn("模式：time -> search", result["replyer_memory_reference"])
            primary, relaxed = search.await_args_list
            self.assertEqual(primary.args, ("游泳",))
            self.assertEqual(primary.kwargs["time_start"], "2025/01/01")
            self.assertEqual(relaxed.kwargs["mode"], "search")
            self.assertEqual(relaxed.kwargs["person_id"], "")
            for key in ("user_id", "group_id", "chat_id", "respect_filter"):
                self.assertEqual(primary.kwargs[key], relaxed.kwargs[key])
        with patch.object(self.service, "search", return_value=MemorySearchResult(filtered=True)) as search:
            result = await turn.runtime.execute("query_memory", params)
            self.assertIn("过滤策略", result["content"])
            self.assertFalse(result["replyer_memory_reference"])
            search.assert_awaited_once()
        with patch.object(self.service, "search", side_effect=[MemorySearchResult(), MemorySearchResult(
            success=False, error="查询失败",
        )]):
            result = await turn.runtime.execute("query_memory", params)
            self.assertFalse(result["success"])
            self.assertEqual(result["content"], "查询失败")

    def test_person_search_notice_survives_preview_and_full_result(self) -> None:
        store = ToolResultStore()
        self.enterContext(patch.object(memory_result_preview, "tool_result_store", store))
        for length in (20, 5000):
            result = MemorySearchResult(hits=[MemoryHit(content="甲" * length), MemoryHit(content="乙" * length)])
            notice = "提示：人物定向检索未命中，已自动降级为关键词检索。"
            content = result.to_text(truncate_content=False)
            preview = memory_result_preview.build_memory_result_preview(
                result, content, session_id=GROUP, limit=5, notice=notice,
            )
            self.assertTrue(preview.startswith(notice + "\n"))
            self.assertLessEqual(len(preview), 2800)
            self.assertIn("甲", preview)
            self.assertIn("乙", preview)
            if length > 2800:
                self.assertEqual(store.get(GROUP, "r1").content, notice + "\n" + content)
                self.assertIsNone(store.get(OTHER, "r1"))
            else:
                self.assertIsNone(store.get(GROUP, "r1"))

    async def test_replyer_reference_uses_only_visible_hits(self) -> None:
        turn = PlannerTurn(
            plugin=self.plugin, session_id=GROUP, user_id="11", passive_replyer=False, tool_specs=build_specs(True, True),
        )
        hit = MemoryHit("周五\n  游泳", hit_type="episode", title="活动", hash_value="内部哈希", metadata={"chat_id": OTHER})
        with patch.object(self.service, "search", return_value=MemorySearchResult(hits=[hit, MemoryHit(SECRET)])):
            result = await turn.runtime.execute("query_memory", {"query": " 行程 ", "mode": "episode", "limit": 1})
        self.assertEqual(result["replyer_memory_reference"], "\n".join([
            REPLYER_MEMORY_REFERENCE_MARKER, "查询：行程", "模式：episode", "命中：1 条", "1. [其他会话] （活动 / episode）周五 游泳",
        ]))
        self.assertNotIn(REPLYER_MEMORY_REFERENCE_MARKER, result["content"])
        self.assertNotIn(SECRET, str(result))
        self.assertNotIn("内部哈希", str(result))
        self.assertNotIn(OTHER, str(result))
        with patch.object(self.service, "search", return_value=MemorySearchResult(filtered=True, hits=[hit])):
            filtered = await turn.runtime.execute("query_memory", {"query": "行程"})
        self.assertNotIn("游泳", str(filtered))
        self.assertFalse(filtered["replyer_memory_reference"])

    async def test_memory_preview_limits_body_and_stores_only_readable_evidence(self) -> None:
        turn = PlannerTurn(
            plugin=self.plugin, session_id=GROUP, user_id="11", passive_replyer=False, tool_specs=build_specs(True, True),
        )
        hits = [MemoryHit(f"第{i}条", metadata={"identity_bindings": "不可见字段" * 500}) for i in range(1, 21)]
        with patch.object(self.service, "search", return_value=MemorySearchResult(hits=hits)):
            short = await turn.runtime.execute("query_memory", {"query": "查询", "limit": 20})
            self.assertFalse(short["already_previewed"])
            self.assertNotIn("不可见字段", short["content"])
            for hit in hits:
                hit.content += "正文" * 300 + "完整结尾"
            result = await turn.runtime.execute("query_memory", {"query": "查询", "limit": 20})
            self.assertTrue(result["already_previewed"])
            self.assertLessEqual(len(result["content"]), 2800)
            self.assertIn("第20条", result["content"])
            self.assertNotIn("不可见字段", result["content"])
            self.assertNotIn("read_tool_result", result["replyer_memory_reference"])
            self.assertLessEqual(len(result["replyer_memory_reference"]), 2800)
            self.assertNotIn("不可见字段", result["replyer_memory_reference"])
            self.assertIn("命中：20 条", result["replyer_memory_reference"])
            self.assertIn("第20条", result["replyer_memory_reference"])
            result_id = re.search(r'result_id="(r\d+)"', result["content"])[1]
            detail = await turn.runtime.execute("read_tool_result", {"result_id": result_id, "keyword": "完整结尾"})
            self.assertIn("完整结尾", detail["content"])
            self.assertNotIn("不可见字段", detail["content"])
            event = MagicMock(unified_msg_origin=GROUP)
            text = await self.plugin.memory_tools.search_memory(event, "查询", limit=20)
            self.assertLessEqual(len(text), 2800)
            self.assertIn("第20条", text)
            self.assertNotIn("不可见字段", text)

    async def test_same_name_profile_and_reply_injection(self) -> None:
        for chat, uid, text in ((GROUP, "11", "喜欢游泳"), (PRIVATE, "33", SECRET), (GROUP, "22", "喜欢围棋")):
            identity = observe_identity(self.store, platform=chat, user_id=uid, aliases=["阿明"])
            self.store.upsert_person_profile_snapshot(identity["person_id"], text)
        turn = PlannerTurn(
            plugin=self.plugin, session_id=GROUP, user_id="11", passive_replyer=False, tool_specs=build_specs(True, True),
        )
        result = await turn.runtime.execute("query_person_profile", {"person_name": "阿明"})
        self.assertIn("无法唯一确定", result["content"])
        with patch.object(self.service, "_invoke", side_effect=RuntimeError("读库失败")) as invoke:
            result = await turn.runtime.execute("query_person_profile", {"person_id": "11", "limit": 1000})
            self.assertFalse(result["success"])
            self.assertIn("读库失败", result["content"])
            self.assertEqual(invoke.await_args.args[1]["limit"], 20)
        result = await turn.runtime.execute("query_person_profile", {"person_id": "11"})
        self.assertEqual(result["content"], "喜欢游泳")
        turn = PlannerTurn(
            plugin=self.plugin, session_id=PRIVATE, user_id="11", passive_replyer=False, tool_specs=build_specs(True, True),
        )
        result = await turn.runtime.execute("query_person_profile", {"person_name": "阿明"})
        self.assertEqual(result["content"], SECRET)
        event = MagicMock()
        event.get_self_id.return_value = "99"
        event.get_sender_id.return_value = "11"
        event.get_sender_name.return_value = "阿明"
        event.get_messages.return_value = []
        event.unified_msg_origin = GROUP
        event.get_extra.return_value = None
        with patch.object(global_config.memory_tuning, "profile_injection", True), \
                patch.object(global_config.a_memorix.person_profile, "enabled", True):
            blocks = await self.plugin.decider._build_planner_injected_user_messages(event, [], [])
        block = "\n".join(blocks)
        self.assertIn("喜欢游泳", block)
        self.assertNotIn("喜欢围棋", block)
        self.assertNotIn(SECRET, block)

    async def test_shared_profile_uses_platform_identity_and_checks_sources(self) -> None:
        for chat in (GROUP, PRIVATE, OTHER):
            identity = observe_identity(self.store, platform=chat, user_id="11", aliases=["甲"])
            self.assertEqual(identity["person_id"], '["Mock","11"]')
        self.store.upsert_person_profile_snapshot(identity["person_id"], SECRET)
        all_profiles = (await self.api.list_profiles())["items"]
        self.assertEqual([item["chat_id"] for item in all_profiles], [OTHER])
        self.request.query = MultiDict({"chat_id": GROUP})
        page = await self.api.list_profiles()
        self.assertEqual([(item["chat_id"], item["person_id"]) for item in page["items"]], [(GROUP, "11")])
        self.assertFalse((await self.service.get_person_profile("11", chat_id=GROUP)).summary)
        self.plugin.memory_config["memory_shared_enabled"] = True
        await self.plugin.memory_flow.start()
        config = global_config.a_memorix.integration
        with patch.object(config, "heuristic_memory_private_to_group_enabled", True), \
                patch.object(config, "heuristic_memory_group_to_private_enabled", True):
            for chat in (GROUP, OTHER, PRIVATE):
                self.assertEqual((await self.service.get_person_profile("11", chat_id=chat)).summary, SECRET)
            result = await self.service.profile_admin(action="query", person_id=identity["person_id"], chat_id=GROUP)
            self.assertEqual(result["profile_text"], SECRET)
            self.assertFalse((await self.service.get_person_profile("11", chat_id="Other:GroupMessage:A")).summary)
            config.heuristic_memory_private_to_group_enabled = False
            self.assertFalse((await self.service.get_person_profile("11", chat_id=GROUP)).summary)
            result = await self.service.profile_admin(action="query", person_id=identity["person_id"], chat_id=GROUP)
            self.assertNotIn(SECRET, str(result))

    async def test_relation_maintenance(self) -> None:
        result = await self.service.ingest_text(
            external_id="trip", chat_id=GROUP, source_type="tool", text="暑假去青岛",
            relations=[{"subject": "暑假", "predicate": "计划前往", "object": "青岛"}],
        )
        self.assertTrue(result.success, result.detail)
        key = self.store.compute_relation_hash("暑假", "计划前往", "青岛")
        frozen = await self.service.freeze_memory(target=key)
        self.assertTrue(frozen.success, frozen.detail)
        self.assertTrue(self.store.get_relation(key)["is_inactive"])
        reinforced = await self.service.reinforce_memory(target=key)
        self.assertTrue(reinforced.success, reinforced.detail)
        self.assertFalse(self.store.get_relation(key)["is_inactive"])
        protected = await self.service.protect_memory(target=key)
        self.assertTrue(protected.success, protected.detail)
        self.assertTrue(self.store.get_relation(key)["is_pinned"])
