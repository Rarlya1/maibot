"""隔离宿主数据目录，实际运行内核、摘要窗口和 Planner 图片工具。"""

from astrbot.api.message_components import Image as MessageImage, Plain
from astrbot.api.star import StarTools
from astrbot.core.star.star import StarMetadata
from astrbot.core.star.star_manager import PluginManager
from contextlib import closing
from io import BytesIO
from PIL import Image
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, MagicMock, patch
import asyncio
import json
import sqlite3
import time

from maibot.astrbot_compat.adapters import memory_model
from maibot.astrbot_compat.core.planner_tools import PlannerTurn, build_specs
from maibot.main import MaiBot
from maibot.src.A_memorix.core.image.component_paths import build_chat_external_ref
from maibot.src.A_memorix.core.runtime.sdk_memory_kernel import SDKMemoryKernel
from maibot.src.A_memorix.core.utils.model_routing import (
    ResolvedLLMModel,
    generate_with_resolved_model,
    resolve_text_generation_model_selector,
)
from maibot.src.A_memorix.runtime_registry import get_runtime_kernel
from maibot.src.chat.message_receive.message import MessageInfo, SessionMessage, UserInfo
from maibot.src.maisaka.memory.image_injector import image_memory_injector
from maibot.src.services.person_fact_reverification import reclassify_historical_person_facts
from maibot.src.services.person_fact_verifier import verify_direct_person_fact


GROUP = "Mock:GroupMessage:A"
PRIVATE = "Mock:FriendMessage:B"


class MemoryHostTest(IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        directory = self.enterContext(TemporaryDirectory())
        self.enterContext(patch.object(StarTools, "get_data_dir", return_value=directory))
        embedding = MagicMock(provider_config={"id": "mock", "embedding_model": "mock", "type": "fake"})
        embedding.get_dim.return_value = 128
        embedding.get_embeddings = AsyncMock(side_effect=lambda texts: [[1.0] + [0.0] * 127 for _ in texts])
        self.context = MagicMock()
        self.context.get_all_embedding_providers.return_value = [embedding]
        self.config = {"webui_config": {"memory_episode_min_messages": 4}}
        self.busy = asyncio.Event()
        self.release = asyncio.Event()
        self.model = MagicMock()
        self.model.meta.return_value.id = "mock"
        self.model.text_chat = AsyncMock(side_effect=self.complete_summary)
        self.enterContext(patch.object(MaiBot, "_provider", return_value=self.model))
        self.context.platform_manager.platform_insts = []
        self.plugin = MaiBot(self.context, self.config)
        await self.plugin.initialize()
        self.assertIsNone(self.plugin.memory_flow._worker_task)
        await self.plugin.on_astrbot_loaded()
        self.flow = self.plugin.memory_flow
        self.service = self.plugin.memory_service

    async def asyncTearDown(self) -> None:
        await self.plugin.terminate()

    async def complete_summary(self, prompt: str, **kwargs) -> SimpleNamespace:
        self.busy.set()
        await self.release.wait()
        example = prompt.split("没有增量时严格返回 ")[1].split("。")[0]
        self.assertEqual(json.loads(example), {"summary": "", "entities": [], "relations": [], "facts": []})
        return SimpleNamespace(completion_text=example)

    async def enqueue(self, chat: str, count: int, start: int = 0) -> None:
        for index in range(start, start + count):
            await self.flow.enqueue(SessionMessage(
                message_id=str(index), platform="Mock", session_id=chat, message_info=MessageInfo(user_info=UserInfo("11", "甲")),
                processed_plain_text="我计划去杭州看花", received_at=time.time(),
            ))

    async def test_idle_embedding_probe_only_calls_provider_on_recovery_or_model_change(self) -> None:
        kernel = await self.service.get_kernel()
        await kernel._stop_background_tasks()
        kernel._background_stopping = False
        kernel._mark_startup_self_check_deferred()
        embedding = self.context.get_all_embedding_providers()[0]
        embedding.get_embeddings.reset_mock()
        probe = self.enterContext(patch.object(kernel, "_recover_embedding_once", wraps=kernel._recover_embedding_once))
        sleep = self.enterContext(patch.object(kernel, "_sleep_background", new=AsyncMock()))
        sleep.side_effect = [None, None, asyncio.CancelledError()]
        with self.assertRaises(asyncio.CancelledError):
            await kernel._embedding_probe_loop()
        probe.assert_awaited_once()
        self.assertTrue(embedding.get_embeddings.await_count)
        self.assertEqual(sleep.await_count, 3)
        embedding.get_embeddings.reset_mock()
        sleep.side_effect = [None, asyncio.CancelledError()]
        with self.assertRaises(asyncio.CancelledError):
            await kernel._embedding_probe_loop()
        embedding.get_embeddings.assert_not_awaited()
        for reason in ("offline", "fingerprint", "new_model"):
            if reason == "offline":
                kernel._set_embedding_degraded(active=True, reason="offline")
            elif reason == "fingerprint":
                kernel._vector_health["error_code"] = "embedding_fingerprint_unavailable"
            else:
                embedding.provider_config["embedding_model"] = "new_model"
            probe.reset_mock()
            sleep.side_effect = [None, asyncio.CancelledError()]
            with self.assertRaises(asyncio.CancelledError):
                await kernel._embedding_probe_loop()
            probe.assert_awaited_once()
            self.assertFalse(kernel._is_embedding_degraded())

    async def test_profile_sweep_consumes_activity_without_repeating_alias_searches(self) -> None:
        kernel = await self.service.get_kernel()
        await kernel._stop_background_tasks()
        kernel._background_stopping = False
        service = kernel.person_profile_service
        sleep = self.enterContext(patch.object(kernel, "_sleep_background", new=AsyncMock()))
        self.enterContext(patch.object(service, "get_person_aliases", return_value=(["甲", "乙"], "甲", [])))
        self.enterContext(patch.object(service, "_classify_profile_evidence", return_value={}))
        retrieve = self.enterContext(patch.object(service.retriever, "retrieve", return_value=[]))
        kernel._mark_person_active("A")
        kernel._mark_person_active("B")
        kernel._enqueue_person_profile_refresh("B", reason="test")
        sleep.side_effect = [None, None, None, asyncio.CancelledError()]
        with self.assertRaises(asyncio.CancelledError):
            await kernel._person_profile_refresh_loop()
        self.assertEqual(retrieve.await_count, 2)
        self.assertNotIn("A", kernel._active_person_timestamps)
        self.assertIn("B", kernel._active_person_timestamps)
        kernel._mark_person_active("A")
        sleep.side_effect = [None, asyncio.CancelledError()]
        with self.assertRaises(asyncio.CancelledError):
            await kernel._person_profile_refresh_loop()
        self.assertEqual(retrieve.await_count, 2)
        self.assertNotIn("A", kernel._active_person_timestamps)
        self.enterContext(patch.object(kernel, "_start_background_tasks", new=AsyncMock()))
        await kernel.refresh_person_profile("A")
        self.assertEqual(retrieve.await_count, 4)

    async def test_single_model_selector_is_bound_to_selected_provider(self) -> None:
        alternate = MagicMock()
        alternate.meta.return_value.id = "alternate"
        alternate.text_chat = AsyncMock(return_value=SimpleNamespace(completion_text="指定模型"))
        self.context.get_all_providers.return_value = [self.model, alternate]
        tasks = memory_model.get_available_models()
        tasks["memory"].temperature = 0.4
        tasks["memory"].max_tokens = 80
        model = ResolvedLLMModel(*resolve_text_generation_model_selector(tasks, "alternate"))
        self.assertTrue(model.is_single_model)
        with patch.object(self.plugin, "_provider", side_effect={"alternate": alternate}.get):
            result = await generate_with_resolved_model(model, "test", "问题", temperature=0.0)
            self.assertEqual(result.completion.response, "指定模型")
            alternate.text_chat.assert_awaited_once_with(prompt="问题", temperature=0.0, max_tokens=80)
            alternate.text_chat.side_effect = RuntimeError("模型离线")
            failed = await generate_with_resolved_model(model, "test", "问题")
            self.assertFalse(failed.success)
            self.assertIn("模型离线", failed.error)
            self.model.text_chat.assert_not_awaited()

    async def test_reload_during_initialization_only_publishes_latest_kernel(self) -> None:
        await self.service.shutdown(permanent=False)
        initialize = SDKMemoryKernel.initialize
        initialized = []

        async def update_during_initialization(kernel: SDKMemoryKernel) -> None:
            await initialize(kernel)
            initialized.append(kernel)
            self.assertIsNone(get_runtime_kernel())
            if len(initialized) == 1:
                self.config["webui_config"]["memory_top_k_final"] = 12
                self.plugin.reload_settings()

        with patch.object(SDKMemoryKernel, "initialize", update_during_initialization):
            async with self.service.use_kernel() as current:
                self.assertIs(current, get_runtime_kernel())
                self.assertEqual(current.config["retrieval"]["top_k_final"], 12)
                self.assertFalse(initialized[0].is_runtime_ready())
                shutdown = asyncio.create_task(self.service.shutdown(permanent=False))
                await asyncio.sleep(0)
                self.assertFalse(shutdown.done())
            await asyncio.wait_for(shutdown, 10)
        self.assertIsNone(get_runtime_kernel())

    async def test_disabled_write_is_not_a_completed_window(self) -> None:
        self.config["webui_config"]["memory_enabled"] = False
        self.plugin.reload_settings()
        summary = await self.service.ingest_summary(external_id="summary", chat_id=GROUP, text="摘要")
        text = await self.service.ingest_text(external_id="text", source_type="text", text="正文")
        for result in (summary, text):
            self.assertFalse(result.success)
            self.assertEqual(result.detail, "a_memorix_disabled")
            self.assertEqual(result.skipped_ids, [])
        self.assertTrue(self.service._coerce_write_result({"skipped_ids": ["duplicate"]}).success)
        self.assertFalse(self.service._coerce_write_result({"success": False, "skipped_ids": ["failed"]}).success)

    async def test_reload_during_summary(self) -> None:
        kernel = await self.service.get_kernel()
        await self.enqueue(GROUP, 4)
        await asyncio.wait_for(self.busy.wait(), 8)
        self.config["webui_config"]["memory_top_k_final"] = 12
        self.plugin.reload_settings()
        reload_task = asyncio.create_task(self.service.get_kernel())
        await asyncio.sleep(0)
        self.assertFalse(reload_task.done())
        self.release.set()
        replacement = await asyncio.wait_for(reload_task, 10)
        self.assertIsNot(kernel, replacement)
        self.assertEqual(replacement.metadata_store.get_summary_checkpoint_count(GROUP), 4)
        self.config["webui_config"]["memory_enabled"] = False
        self.plugin.reload_settings()
        await self.flow.start()
        self.assertFalse(replacement.is_runtime_ready())
        self.config["webui_config"]["memory_enabled"] = True
        self.plugin.reload_settings()
        await self.flow.start()
        self.assertTrue((await self.service.get_kernel()).is_runtime_ready())

    async def test_restart_resumes_windows_without_new_message(self) -> None:
        await self.enqueue(GROUP, 4)
        await asyncio.wait_for(self.busy.wait(), 8)
        await self.enqueue(PRIVATE, 3)
        kernel = await self.service.get_kernel()
        metadata = StarMetadata(
            name="maibot", author="Rarlya", star_cls_type=MaiBot, star_cls=self.plugin
        )
        pending = asyncio.Event()
        with patch.object(StarTools, "_context", None), patch.object(
            self.plugin, "_writer_of_sent_images", new=lambda *_: pending.wait(),
        ):
            await self.plugin._write_sent_image_blocks(SimpleNamespace(unified_msg_origin=GROUP), [MessageImage(file="one")])
            writer, = self.plugin._image_tasks
            manager = PluginManager(self.context, self.context.get_config())
            await manager._terminate_plugin(metadata)
        self.assertTrue(writer.cancelled())
        self.assertFalse(self.plugin._image_tasks)
        self.assertFalse(kernel._runtime_writer_lock.held)
        with closing(sqlite3.connect(self.flow._path)) as conn:
            counts = dict(conn.execute("SELECT session, COUNT(*) FROM pending GROUP BY session"))
        self.assertEqual(counts, {GROUP: 4, PRIVATE: 3})
        self.release.set()
        self.context.platform_manager.platform_insts = [MagicMock()]
        self.plugin = MaiBot(self.context, self.config)
        await self.plugin.initialize()
        await asyncio.wait_for(self.plugin.memory_flow._queue.join(), 10)
        store = (await self.plugin.memory_service.get_kernel()).metadata_store
        self.assertEqual(store.get_summary_checkpoint_count(GROUP), 4)
        with closing(sqlite3.connect(self.plugin.memory_flow._path)) as conn:
            counts = dict(conn.execute("SELECT session, COUNT(*) FROM pending GROUP BY session"))
        self.assertEqual(counts, {PRIVATE: 3})

    async def test_completed_window_replay_and_next_increment(self) -> None:
        kernel = await self.service.get_kernel()
        store = kernel.metadata_store
        store.record_summary_checkpoint(
            external_id=f"chat_auto_summary:{GROUP}:0:3", chat_id=GROUP, trigger_message_count=4,
        )
        await self.enqueue(GROUP, 4)
        await asyncio.wait_for(self.flow._queue.join(), 10)
        self.model.text_chat.assert_not_awaited()
        self.assertEqual(self.flow._states[GROUP].last_trigger_message_count, 4)
        self.assertTrue((await kernel._recover_embedding_once())["success"])
        self.model.text_chat.side_effect = [
            SimpleNamespace(completion_text=json.dumps({
                "summary": "[U1]计划前往杭州。", "entities": ["[U1]", "杭州"],
                "relations": [{"subject": "[U1]", "predicate": "计划前往", "object": "杭州"}],
                "facts": [{"fact_id": "f1", "text": "[U1]计划前往杭州", "image_evidence": []}],
            })),
            SimpleNamespace(completion_text=json.dumps({
                "decisions": [{"fact_id": "f1", "action": "keep", "target_id": None, "candidate_ids": []}],
                "relation_support": {"0": ["f1"]},
            })),
        ]
        await self.enqueue(GROUP, 4, start=4)
        await asyncio.wait_for(self.flow._queue.join(), 10)
        self.assertEqual(store.get_summary_checkpoint_count(GROUP), 8)
        paragraph = store.get_chat_summary_history(GROUP)[0]
        self.assertIn("杭州", paragraph["content"])
        self.assertIn(paragraph["hash"], kernel._paragraph_store())

    async def test_image_retry_after_kernel_commit_preserves_occurrence_and_statement(self) -> None:
        image = BytesIO()
        Image.new("RGB", (32, 32), "blue").save(image, "PNG")
        worker = self.plugin.image_writeback
        await worker.shutdown()
        with patch.object(self.plugin.image_manager, "get_cached_image_description", side_effect=[OSError("离线"), "蓝图"]):
            await worker.enqueue(GROUP, "replayed", "11", time.time(), "原话", {"0": image.getvalue()})
            async with asyncio.timeout(10):
                while not (await asyncio.to_thread(worker.list_jobs))["items"][0]["attempts"]:
                    await asyncio.sleep(0.02)
            await worker.shutdown()
            kernel = await self.service.get_kernel()
            store = kernel.metadata_store
            ref = build_chat_external_ref(chat_id=GROUP, message_id="replayed", component_path="0")
            first = store.get_image_occurrence_by_ref(ref)
            await worker.start()
            async with asyncio.timeout(10):
                while not (await asyncio.to_thread(worker.list_jobs, "done"))["total"]:
                    await asyncio.sleep(0.05)
        self.assertEqual(store.get_image_occurrence_by_ref(ref)["occurrence_id"], first["occurrence_id"])
        observations = store.list_image_observations([first["occurrence_id"]])
        self.assertCountEqual([item["text"] for item in observations], ["原话", "[图片：蓝图]"])

    async def test_planner_image_lookup(self) -> None:
        image = BytesIO()
        Image.new("RGB", (32, 32), "red").save(image, "PNG")
        turn = PlannerTurn(
            plugin=self.plugin, session_id=GROUP, user_id="11", passive_replyer=False,
            tool_specs=build_specs(True, True, image_memory_enabled=True),
        )
        for chat, message in ((PRIVATE, "private"), (GROUP, "first")):
            ref = build_chat_external_ref(chat_id=chat, message_id=message, component_path="0")
            result = await self.service.image_memory(
                action="ingest", image_bytes=image.getvalue(), external_ref=ref, chat_id=chat,
                message_id=message, component_path="0", user_statement=message,
            )
            self.assertTrue(result["success"], result)
        event = MagicMock(unified_msg_origin=GROUP)
        event.message_obj.message_id = "current"
        event.message_obj.timestamp = time.time()
        components = [SimpleNamespace(type="image"), Plain("current")]
        event.get_messages.return_value = components
        hashes = {}
        with patch("maibot.astrbot_compat.event.receive.read_image_bytes", return_value=image.getvalue()):
            await self.plugin._write_image_memory(event, hashes)
        self.assertEqual(hashes, {"0": result["content_hash"]})
        async with asyncio.timeout(5):
            while not (await asyncio.to_thread(self.plugin.image_writeback.list_jobs, "done"))["total"]:
                await asyncio.sleep(0.01)
        result = await turn.runtime.execute("query_image_memory", {"message_id": "current", "component_path": "0"})
        self.assertIn("同一图片", result["content"])
        self.assertIn("first", result["content"])
        self.assertNotIn("current", result["content"])
        self.assertNotIn("private", result["content"])

        injection = await image_memory_injector.build_injection_message(
            session_id=GROUP, search=self.service.image_memory,
            source_messages=[{"message_id": "current", "components": components, "image_memory_hashes": hashes}],
        )
        self.assertIn("first", injection)
        self.assertNotIn("current", injection)
        self.assertNotIn("private", injection)

    async def test_metadata_only_then_backfill(self) -> None:
        kernel = await self.service.get_kernel()
        await kernel._stop_background_tasks()
        with patch.object(kernel, "_start_background_tasks", new=AsyncMock()):
            kernel._set_embedding_degraded(active=True, reason="offline")
            result = await self.service.ingest_summary(external_id="offline", chat_id=GROUP, text="周日去西湖划船")
            self.assertTrue(result.success, result.detail)
            key = kernel.metadata_store.get_external_memory_ref("offline")["paragraph_hash"]
            self.assertNotIn(key, kernel._paragraph_store())
            self.assertEqual(kernel.metadata_store.get_paragraph_vector_backfill_status_counts()["pending"], 1)
            kernel._set_embedding_degraded(active=False)
            report = await kernel._run_paragraph_backfill_once()
            self.assertTrue(report["success"], report)
            self.assertEqual(report["done"], 1)
            self.assertIn(key, kernel._paragraph_store())
            self.assertEqual((await kernel._run_paragraph_backfill_once())["processed"], 0)

    async def test_person_fact_after_reply(self) -> None:

        writer = self.flow.fact_writeback
        self.assertIsNotNone(writer._worker_task)
        self.config["webui_config"].update(memory_episode_min_messages=20)
        self.plugin.reload_settings()
        await self.flow.start()
        event = MagicMock(unified_msg_origin=GROUP)
        extras = {}
        event.set_extra.side_effect = extras.__setitem__
        event.get_extra.side_effect = extras.get
        event.get_platform_name.return_value = "adapter"
        event.get_self_id.return_value = "99"
        event.get_group_id.return_value = "group"
        event.get_sender_name.return_value = "甲"
        event.get_sender_id.return_value = "11"
        event.get_message_str.return_value = "我最喜欢打羽毛球"
        event.get_messages.return_value = [Plain("我最喜欢打羽毛球")]
        event.message_obj.message_id = "actual"
        with patch("maibot.src.chat.message_receive.bot.is_command_message", return_value=False):
            await self.plugin.on_feature_message(event)
        entry = self.plugin._new_entry(event)
        self.assertEqual(entry["_fact_text"], "我最喜欢打羽毛球")
        other = {"message_id": "other", "sender_id": "22", "sender": "乙", "_fact_text": "我会弹钢琴"}
        event._planner_state = {"batch": [entry, other], "quote_target_id": "actual", "selected_message_id": "other"}
        self.model.text_chat.side_effect = None
        self.model.text_chat.return_value = SimpleNamespace(completion_text=json.dumps([
            {"fact": "甲最喜欢打羽毛球", "evidence_message_id": "actual", "evidence_quote": "我最喜欢打羽毛球"},
            {"fact": "甲喜欢弹钢琴", "evidence_message_id": "other", "evidence_quote": "我会弹钢琴"},
            {"fact": "甲喜欢游泳", "evidence_message_id": "actual", "evidence_quote": "我最喜欢打羽毛球"},
        ]))
        event.get_result.return_value.chain = [Plain("你每周都会去打羽毛球吗")]
        event._planner_state["batch"].append(dict(other, message_id="actual"))
        await self.plugin.on_after_message_sent(event)
        await asyncio.wait_for(writer._queue.join(), 10)
        self.model.text_chat.assert_not_awaited()
        event._planner_state["batch"].pop()
        for text in ("好的", "你每周都会去打羽毛球吗", "你喜欢打双打吗"):
            event.get_result.return_value.chain = [Plain(text)]
            await self.plugin.on_after_message_sent(event)
        await asyncio.wait_for(writer._queue.join(), 10)
        self.assertEqual(self.model.text_chat.await_count, 1)
        store = (await self.service.get_kernel()).metadata_store
        claims = store.query("SELECT scope_id, value_text, authority FROM fact_claims")
        self.assertEqual(claims, [{"scope_id": json.dumps(["Mock", "11"], separators=(",", ":")),
                                   "value_text": "甲最喜欢打羽毛球", "authority": "direct_user"}])
        metadata = json.loads(store.query("SELECT metadata FROM paragraphs")[0]["metadata"])
        self.assertEqual(metadata["evidence_message_ids"], ["actual"])
        self.assertEqual((metadata["platform"], metadata["session_id"]), ("adapter", GROUP))
        claim_id = store.query("SELECT claim_id FROM fact_claims")[0]["claim_id"]
        result = await self.service.fact_admin(
            action="update", claim_id=claim_id, authority="summary_derived", stability="uncertain",
            profile_section="uncertain_notes", reason="test",
        )
        self.assertTrue(result["success"], result)
        report = await reclassify_historical_person_facts(self.service)
        self.assertEqual(report["promoted"], 1, report)
        self.assertEqual((await reclassify_historical_person_facts(self.service))["promoted"], 0)
        self.config["webui_config"]["memory_person_fact_writeback_enabled"] = False
        self.plugin.reload_settings()
        await self.flow.start()
        self.assertIsNone(writer._worker_task)
        self.assertFalse(writer._extraction_cache)

    def test_direct_person_fact_requires_same_sender_stream_and_quote(self) -> None:
        message = SessionMessage(
            message_id="m1", platform="adapter", session_id=GROUP, message_info=MessageInfo(UserInfo("11", "甲")),
            processed_plain_text="我喜欢猫。",
        )
        common = {
            "message": message, "fact": "她喜欢猫。", "evidence_quote": "我喜欢猫", "evidence_message_id": "m1",
            "person_id": json.dumps(["Mock", "11"], separators=(",", ":")), "person_name": "甲", "session_id": GROUP,
        }
        self.assertTrue(verify_direct_person_fact(**common))
        with patch.object(message, "message_info", None):
            self.assertFalse(verify_direct_person_fact(**common))
        with patch.object(message.message_info.user_info, "user_id", " "):
            empty_person = json.dumps(["Mock", " "], separators=(",", ":"))
            self.assertFalse(verify_direct_person_fact(**{**common, "person_id": empty_person}))
        for change in (
            {"session_id": PRIVATE}, {"evidence_message_id": "m2"}, {"person_id": "other"},
            {"evidence_quote": "我喜欢狗。"}, {"fact": "她喜欢狗。"},
        ):
            self.assertFalse(verify_direct_person_fact(**{**common, **change}))
        for text in ("朋友转述说：我喜欢猫。", "我喜欢猫吗？", "我喜欢猫。才怪", "我喜欢猫，但现在不喜欢了。"):
            message.processed_plain_text = text
            self.assertFalse(verify_direct_person_fact(**common))
        for text in ("我朋友喜欢猫", "我暂时喜欢猫"):
            message.processed_plain_text = text
            self.assertFalse(verify_direct_person_fact(**{**common, "evidence_quote": text, "fact": "她" + text[1:]}))
        message.processed_plain_text = "我喜欢猫。"
        message.is_bot = True
        self.assertFalse(verify_direct_person_fact(**common))
