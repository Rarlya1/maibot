"""管理页的会话汇总、筛选与分页。"""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, MagicMock, patch
from werkzeug.datastructures import MultiDict
import asyncio
import numpy as np
import sqlite3

from maibot.astrbot_compat.core import page_api
from maibot.astrbot_compat.utils import PlannerTraceStore, field_specs, prompt_defaults, render_template
from maibot.src.common.prompt_i18n import load_prompt
from maibot.src.emoji_system import EmojiManager
from maibot.src.storage import MemoryStore


class DashboardApiTest(IsolatedAsyncioTestCase):
    def test_prompt_paths_preserve_config_keys(self) -> None:
        defaults = prompt_defaults()
        for path in field_specs():
            if path.startswith("prompt_"):
                self.assertTrue(defaults[path.removeprefix("prompt_")].strip(), path)
        self.assertIn("{{emoji_num}}", defaults["emoji_replace_prompt"])
        self.assertIn("连续定时等待", defaults["wait_reminder"])
        self.assertNotEqual(defaults["planner_default_private"], defaults["planner_default_group"])

    def test_formatted_prompt_defaults_match_host_fields_and_preserve_source_text(self) -> None:
        defaults = prompt_defaults()
        for path, field in field_specs().items():
            if path.startswith("prompt_"):
                self.assertEqual(field["default"], defaults[path.removeprefix("prompt_")], path)
        prompt = render_template(
            defaults["infer_jargon"], content="{{nickname}}", nickname="小麦", evidence="原始证据",
            previous_meaning_section="", previous_meaning_instruction="",
        )
        self.assertEqual(prompt, load_prompt(
            "jargon_inference_with_context", content="{{nickname}}", bot_name="小麦", raw_content_list="原始证据",
            previous_meaning_section="", previous_meaning_instruction="",
        ))
        self.assertIn("其中的小麦的发言", prompt)
        self.assertIn("原始证据", prompt)
        self.assertIn('推断"{{nickname}}"', prompt)
        self.assertIn('{\n  "meaning":', prompt)
        self.assertNotIn("{{previous_meaning", prompt)
        self.assertIn('[speaker:', render_template(defaults["learn_style"], chat_str="[speaker:USER]"))
        self.assertIn("不要总结 SELF", defaults["learn_style"])

    def setUp(self) -> None:
        self.root = Path(self.enterContext(TemporaryDirectory()))

    def test_feature_store_does_not_create_or_drop_legacy_memory_tables(self) -> None:
        path = self.root / "features.db"
        store = MemoryStore(path)
        self.assertEqual(store.stats(), {"expressions": 0, "jargons": 0, "emojis": 0})
        store.close()
        db = sqlite3.connect(path)
        self.addCleanup(db.close)
        tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        self.assertFalse(tables & {"memories", "entities", "relations"})
        db.executescript("CREATE TABLE memories(content TEXT); INSERT INTO memories VALUES ('旧数据');")
        store = MemoryStore(path)
        self.addCleanup(store.close)
        self.assertEqual(db.execute("SELECT content FROM memories").fetchall(), [("旧数据",)])

    async def test_manual_emoji_cleanup_preserves_response_fields(self) -> None:
        store = MemoryStore(self.root / "features.db")
        self.addCleanup(store.close)
        store.upsert_emoji("one", "missing.png")
        api = page_api.PageApi(SimpleNamespace(emoji_manager=EmojiManager(store, self.root / "cache"), config={}))
        with patch.object(page_api, "json_response", side_effect=lambda data: data):
            response = await api.run_emoji_cleanup()
        self.assertEqual(response["result"], {
            "files": 0, "bytes": 0, "marked_no_file": 1, "orphan_files": 0, "orphan_bytes": 0,
            "records": 0, "restored_flags": 0, "skipped_registered": 0,
        })

    async def test_emoji_tag_edits_during_indexing_rebuild_only_latest_labels(self) -> None:
        store = MemoryStore(self.root / "features.db")
        self.addCleanup(store.close)
        store.upsert_emoji("one", "one.png", registered=True)
        entered = asyncio.Event()
        release = asyncio.Event()
        requests = []

        async def embed(text: str) -> np.ndarray:
            requests.append(text)
            if text == "猫":
                entered.set()
                await release.wait()
                return np.array([1., 0.])
            return np.array([0., 1.])

        manager = EmojiManager(store, self.root, embed=embed, embed_model="A")
        self.addAsyncCleanup(manager.shutdown)
        api = page_api.PageApi(SimpleNamespace(feature_store=store, emoji_manager=manager, config={}))
        request = SimpleNamespace(json=AsyncMock())
        self.enterContext(patch.object(page_api, "request", request))
        self.enterContext(patch.object(page_api, "json_response", side_effect=lambda data: data))
        for tag in ("猫", "小狗", "狐狸"):
            request.json.return_value = {"file_hash": "one", "content_tags": [tag]}
            response = await api.update_emoji_tags()
            self.assertEqual(response, {"file_hash": "one", "content_tags": [tag], "emotion_tags": None})
            if tag == "猫":
                await asyncio.wait_for(entered.wait(), 3)
        release.set()
        await asyncio.gather(*manager._pending_indexes.values())
        self.assertEqual(requests, ["猫", "狐狸"])
        self.assertEqual(store.get_emoji("one")["content_tags"], ["狐狸"])
        np.testing.assert_array_equal(store.emoji_vectors("content", "A")["one"], [0., 1.])
        self.assertFalse(manager._pending_indexes)

    async def test_trace_sessions_ignore_detail_limit(self) -> None:
        store = PlannerTraceStore(self.root)
        for index, session in enumerate(("A", "B", "A")):
            store.write_trace({"trace_id": str(index), "session_id": session, "timestamp": str(index)})
        api = page_api.PageApi(MagicMock())
        query = MultiDict({"view": "sessions", "limit": "1"})
        self.enterContext(patch.object(page_api, "request", SimpleNamespace(query=query)))
        self.enterContext(patch.object(page_api.StarTools, "get_data_dir", return_value=self.root))
        self.enterContext(patch.object(page_api, "json_response", side_effect=lambda data: data))
        self.enterContext(patch.object(api, "_session_names", AsyncMock(return_value={})))
        rows = (await api.list_planner_traces())["items"]
        self.assertEqual([(r["session_id"], r["count"], r["timestamp"]) for r in rows], [("A", 2, "2"), ("B", 1, "1")])
        query.pop("view")
        query["session_id"] = "A"
        self.assertEqual([r["trace_id"] for r in (await api.list_planner_traces())["items"]], ["2"])

    def test_filtered_page_totals(self) -> None:
        store = MemoryStore(self.root / "features.db")
        self.addCleanup(store.close)
        for session in ("A", "B"):
            for term in ("飞花一", "飞花二", "青叶"):
                store.upsert_expression(session, term, "示例")
                store.upsert_jargon(session, term, "示例")
        for fetch in (store.all_expressions, store.all_jargons):
            rows = fetch(session_id="A", search="飞花")
            self.assertEqual(len(rows), 2)
            for offset in (0, 1, 2):
                page = fetch(session_id="A", search="飞花", offset=offset, limit=1, with_total=True)
                self.assertEqual(page, (rows[offset:offset + 1], 2))

    async def test_review_approval_restores_only_original_chat(self) -> None:
        store = MemoryStore(self.root / "features.db")
        self.addCleanup(store.close)
        store.upsert_expression("B", "告别", "回聊")
        other = store.all_expressions()[0]
        log = store.append_ai_review_log(
            session_id="A", situation="告别", style="回聊", expression_id=other["id"],
            passed=False, reason="误判", source="expression_learner",
        )
        api = page_api.PageApi(SimpleNamespace(feature_store=store, config={}))
        self.enterContext(patch.object(page_api, "json_response", side_effect=lambda data: data))
        self.enterContext(patch.object(api, "_session_names", AsyncMock(return_value={"A": "示例群"})))
        request = SimpleNamespace(query=MultiDict({"session_id": "A", "passed": "false"}), json=AsyncMock())
        self.enterContext(patch.object(page_api, "request", request))
        await api.approve_expression_review_log(log["id"])
        await api.approve_expression_review_log(log["id"])
        rows = store.all_expressions("A", review_filter="user_checked")
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["weight"], 1)
        self.assertEqual(store.all_expressions("B"), [other])
        record, = (await api.expression_reviews())["items"]
        self.assertTrue(record["rescued"])
        self.assertEqual(record["rescued_expression_id"], rows[0]["id"])
        self.assertFalse(record["passed"])

    def test_review_filters_use_insertion_order_and_repeat_approval_keeps_first_rescue(self) -> None:
        store = MemoryStore(self.root / "reviews.db")
        self.addCleanup(store.close)
        logs = [store.append_ai_review_log(
            session_id="A", situation="告别", style=style, passed=passed, reason="评估", source="learn_before_upsert",
        ) for style, passed in (("回见", False), ("回聊", True), ("再会", False))]
        self.assertEqual(store.get_recent_ai_review_logs("A", 1, False)[0]["id"], logs[-1]["id"])
        self.assertEqual(store.get_recent_ai_review_logs("A", 1, True)[0]["id"], logs[1]["id"])
        result = store.approve_expression_review_log(logs[0]["id"])
        store.approve_expression_review_log(logs[0]["id"])
        self.assertEqual(store.get_recent_ai_review_logs("A")[-1]["rescued_expression_id"], result["data"]["id"])
        self.assertEqual(store._conn.execute("SELECT COUNT(*) FROM expression_reviews").fetchone()[0], 4)

    async def test_quick_review_and_concurrent_conflict(self) -> None:
        store = MemoryStore(self.root / "features.db")
        self.addCleanup(store.close)
        for style in ("回聊", "明天见"):
            store.upsert_expression("A", "告别", style)
        api = page_api.PageApi(SimpleNamespace(feature_store=store, config={}))
        self.enterContext(patch.object(page_api, "json_response", side_effect=lambda data: data))
        self.enterContext(patch.object(api, "_session_names", AsyncMock(return_value={"A": "示例群"})))
        request = SimpleNamespace(query=MultiDict({"order": "random"}), json=AsyncMock())
        self.enterContext(patch.object(page_api, "request", request))
        first, second = (await api.review_list())["items"]
        request.query["exclude_ids"] = str(first["id"])
        self.assertEqual((await api.review_list())["items"], [second])
        request.json.return_value = {"items": [
            {"id": first["id"], "approved": True, "require_unchecked": True},
            {"id": first["id"], "approved": False, "require_unchecked": True},
            {"id": second["id"], "approved": False},
        ]}
        result = await api.batch_review_expressions()
        self.assertEqual((result["succeeded"], result["failed"]), (2, 1))
        store.upsert_expression("A", first["situation"], first["style"], modified_by="ai")
        stats = await api.review_stats()
        self.assertEqual((stats["total"], stats["unchecked"], stats["user_checked"]), (1, 0, 1))
