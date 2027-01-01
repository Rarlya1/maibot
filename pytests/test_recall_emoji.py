"""验证聊天印象、表达意图和表情维护状态的宿主边界。"""

from datetime import datetime
from io import BytesIO
from pathlib import Path
from PIL import Image
from pydantic import ValidationError
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, patch
import asyncio
import hashlib
import numpy as np
import os
import time

from maibot.src.chat.message_receive.message import MessageInfo, SessionMessage, UserInfo
from maibot.src.common.data_models.message_component_data_model import AtComponent, MessageSequence, ReplyComponent
from maibot.src.config.config import EmojiCacheCleanupConfig, global_config
from maibot.src.emoji_system.emoji_cache_cleanup import run_emoji_cache_cleanup
from maibot.src.emoji_system.emoji_manager import EmojiManager, _parse_tags
from maibot.src.emoji_system.semantic_match import (
    _index_emoji, _select_match, backfill_emoji_index, match_emoji_description, schedule_emoji_index,
)
from maibot.src.maisaka.builtin_tool.reply import get_tool_spec as reply_spec
from maibot.src.maisaka.memory.heuristic_injector import HeuristicMemoryInjector
from maibot.src.services.memory_service import MemoryHit, MemorySearchResult
from maibot.src.storage import MemoryStore


class RecallEmojiTest(IsolatedAsyncioTestCase):
    def test_match_uses_stricter_recovery_and_limits_score_window(self) -> None:
        scores = {"old": 1.0, "recent": 1.0, "new": 1.0, "outside": 0.8}
        emojis = {key: {"last_use_at": 0.0} for key in scores}
        emojis["old"]["last_use_at"] = 970.0
        with patch("maibot.src.emoji_system.semantic_match.random.choices", return_value=["new"]) as pick:
            self.assertEqual(_select_match(scores, emojis, datetime.fromtimestamp(1000.0), ["old", "recent"]), "new")
        self.assertEqual(pick.call_args.args[0], ["old", "recent", "new"])
        for weight, expected in zip(pick.call_args.kwargs["weights"], [0.24, 0.2, 1.0], strict=True):
            self.assertAlmostEqual(weight, expected)

        for recent in (["recent", "recent"], ["removed", "recent"]):
            with self.subTest(recent=recent), patch(
                "maibot.src.emoji_system.semantic_match.random.choices", return_value=["new"],
            ) as pick:
                _select_match(scores, emojis, datetime.fromtimestamp(1000.0), recent)
                self.assertAlmostEqual(pick.call_args.kwargs["weights"][1], 0.2)

    async def test_impression_scope_and_reset(self) -> None:
        group = "Mock:GroupMessage:A"
        private = "Mock:FriendMessage:B"
        history = [
            {"role": "assistant", "tool_calls": [{"id": "s"}], "content": "工具调用"},
            {"role": "tool", "tool_call_id": "s", "content": "工具结果"},
            {"role": "user", "content": [{"type": "text", "text": text} for text in (
                "想去\n杭州", "<system_reminder>User ID: 11, Nickname: 甲</system_reminder>", "消息id：1",
            )]},
            {"role": "assistant", "content": "上次去了哪里"},
        ]
        self.enterContext(patch("maibot.src.maisaka.memory.heuristic_injector.load_history", return_value=history))
        hit = MemoryHit("上次的杭州之行", source=f"chat_summary:{group}")
        other = MemoryHit("私聊", source=f"chat_summary:{private}")
        person = MemoryHit("甲喜欢西湖", source='person_fact:["Mock","11"]', metadata={"chat_id": group})
        unrelated = MemoryHit("乙喜欢西湖", source='person_fact:["Mock","22"]', metadata={"chat_id": group})
        service = SimpleNamespace(plugin=SimpleNamespace(context=SimpleNamespace(conversation_manager=None)),
                                  search=AsyncMock(return_value=MemorySearchResult(hits=[
                                      other, unrelated, MemoryHit("没有来源"), hit, hit, person,
                                  ])))
        injector = HeuristicMemoryInjector(service)
        llm = AsyncMock(return_value=SimpleNamespace(response="聊杭州旅行"))
        self.enterContext(patch.object(injector._impression_client, "generate_response", llm))
        self.enterContext(patch.multiple(global_config.memory_tuning, heuristic_window_size=2,
                                         heuristic_cache_ttl_seconds=300, heuristic_min_interval=180,
                                         heuristic_recall_enabled=True, cross_chat_enabled=False, heuristic_recall_limit=2))
        for chat, expected in ((group, [hit, person]), (group, [hit, person]), (private, [other])):
            result = await injector.build_injection_message(chat)
            self.assertEqual(result, expected)
        self.assertEqual(llm.await_count, 2)
        self.assertIn("甲: 想去 杭州", llm.await_args.args[0])
        self.assertNotIn("工具结果", llm.await_args.args[0])
        self.assertEqual(service.search.await_args.args[0], "聊杭州旅行")
        self.assertEqual(service.search.await_args.kwargs["limit"], 8)
        self.assertEqual(service.search.await_args.kwargs["shared_chat_ids"], [private])
        history.append({"role": "user", "content": "新话题\n消息id：2"})
        self.assertEqual(await injector.build_injection_message(group), [hit])
        self.assertEqual(llm.await_count, 2)
        history.clear()
        self.assertEqual(await injector.build_injection_message(group), [])
        history.extend([{"role": "user", "content": "新会话\n消息id：3"}, {"role": "assistant", "content": "好"}])
        await injector.build_injection_message(group)
        self.assertEqual(llm.await_count, 3)
        with patch.object(global_config.memory_tuning, "heuristic_cache_ttl_seconds", 0):
            self.assertEqual(await injector.build_injection_message(group), [])
        self.assertEqual(await injector.build_injection_message(group), [])

    async def test_impression_keeps_body_blocks_without_quote_metadata_or_foreign_pending(self) -> None:
        group = "Mock:GroupMessage:A"
        history = [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,private"}},
            *({"type": "text", "text": text} for text in (
                "杭州", "游泳", "<Quoted Message>\n别人的引用\n</Quoted Message>",
                "<system_reminder>User ID: 11, Nickname: 甲</system_reminder>", "消息id：1",
            )),
        ]}, {"role": "assistant", "content": "一起去吧"}, {"role": "user", "is_notify": True, "content": "通知"}]
        self.enterContext(patch("maibot.src.maisaka.memory.heuristic_injector.load_history", return_value=history))
        self.enterContext(patch.multiple(global_config.memory_tuning, heuristic_window_size=2, cross_chat_enabled=False,
                                         heuristic_recall_enabled=True, heuristic_cache_ttl_seconds=0))
        service = SimpleNamespace(plugin=SimpleNamespace(context=SimpleNamespace(conversation_manager=None)),
                                  search=AsyncMock(return_value=MemorySearchResult()))
        injector = HeuristicMemoryInjector(service)
        foreign = SessionMessage(message_id="other", session_id="Mock:GroupMessage:B", processed_plain_text="别的群")
        with patch.object(injector._impression_client, "generate_response", return_value=SimpleNamespace(response="行程")) as llm:
            await injector.build_injection_message(group, [foreign])
        prompt = llm.await_args.args[0]
        self.assertIn("甲: [图片] 杭州 游泳", prompt)
        self.assertIn("一起去吧", prompt)
        for excluded in ("别人的引用", "别的群", "通知", "system_reminder", "消息id：1", "base64"):
            self.assertNotIn(excluded, prompt)

    async def test_impression_active_mention_and_quote_use_allowed_sources(self) -> None:
        group = "Mock:GroupMessage:A"
        other = "Mock:GroupMessage:B"
        pending = SessionMessage(
            message_id="new", session_id=group, processed_plain_text="看看这次行程",
            message_info=MessageInfo(user_info=UserInfo(user_id="11", user_nickname="甲")),
            raw_message=MessageSequence([AtComponent("22"), ReplyComponent("old", target_message_sender_id="33")]),
        )
        history = [{"role": "assistant", "content": "聊聊"}, {"role": "user", "content": "旧正文\n消息id：new"}]
        self.enterContext(patch("maibot.src.maisaka.memory.heuristic_injector.load_history", return_value=history))
        hits = [
            MemoryHit(uid, source=f'person_fact:["Mock","{uid}"]', metadata={"chat_id": group})
            for uid in ("11", "22", "33", "44")
        ]
        hits.extend([
            MemoryHit("其他群同用户", source='person_fact:["Mock","11"]', metadata={"chat_id": other}),
            MemoryHit("未授权会话", source='person_fact:["Mock","11"]', metadata={"chat_id": "Mock:FriendMessage:11"}),
            MemoryHit("来源未知", source='person_fact:["Mock","11"]'),
            MemoryHit("其他群事件", hit_type="episode", source=f"chat_summary:{other}"),
            MemoryHit("跨群摘要", source=f"chat_summary:{other}"),
        ])
        service = SimpleNamespace(plugin=SimpleNamespace(context=SimpleNamespace(conversation_manager=None)),
                                  chat_ids=AsyncMock(return_value=[group, other]),
                                  search=AsyncMock(return_value=MemorySearchResult(hits=hits)))
        injector = HeuristicMemoryInjector(service)
        self.enterContext(patch.multiple(global_config.memory_tuning, heuristic_window_size=2, cross_chat_enabled=True,
                                         heuristic_recall_enabled=True, heuristic_recall_limit=6))
        with patch.object(injector._impression_client, "generate_response", return_value=SimpleNamespace(response="行程")) as llm:
            result = await injector.build_injection_message(group, [pending])
        self.assertEqual([hit.content for hit in result], ["11", "22", "33", "其他群同用户", "跨群摘要"])
        self.assertEqual(service.search.await_args.kwargs["limit"], 20)
        self.assertIn("聊聊", llm.await_args.args[0])
        self.assertNotIn("旧正文", llm.await_args.args[0])
        self.assertEqual(injector._states[group].last_message_count, 2)

    def test_intent_only_in_fine_mode(self) -> None:
        for enabled in (False, True):
            with patch.object(global_config.expression, "use_vector_expression", enabled):
                self.assertEqual("expression_intent" in reply_spec().parameters_schema["properties"], enabled)

    def test_tag_normalization_and_validation(self) -> None:
        self.assertEqual(_parse_tags('{"is_emoji":false,"emotion_tags":[],"content_tags":[]}'), (False, [], []))
        self.assertEqual(_parse_tags('{"is_emoji":true,"emotion_tags":[" 乐 ","乐"],"content_tags":["", "猫 ","猫"]}'),
                         (True, ["乐"], ["猫"]))
        for tags in ('[" "]', '["一","二","三","四","五","六"]', '"猫"'):
            with self.assertRaises(ValidationError):
                _parse_tags('{"is_emoji":true,"emotion_tags":[],"content_tags":' + tags + '}')

    async def test_ban_and_processed_survive_reopen(self) -> None:
        root = Path(self.enterContext(TemporaryDirectory()))
        store = MemoryStore(root / "features.db")
        store.upsert_emoji("a", "a.png", registered=True)
        self.assertTrue(store.set_emoji_maintenance("a", banned=True))
        store.close()
        store = MemoryStore(root / "features.db")
        self.addCleanup(store.close)
        self.assertTrue(store.get_emoji("a")["is_banned"])
        self.assertFalse(store.set_emoji_registered("a", True))
        self.assertFalse(store.list_emojis(registered_only=True))
        self.assertFalse(store.unregistered_emojis())
        self.assertTrue(store.set_emoji_maintenance("a", banned=False))
        self.assertFalse(store.get_emoji("a")["registered"])
        self.assertTrue(store.set_emoji_registered("a", True))
        store.upsert_emoji("b", "b.png", content_tags=["猫"])
        (root / "b.png").touch()
        manager = EmojiManager(store, root, describer=AsyncMock(), max_reg=1, do_replace=False)
        self.assertEqual(await manager.register_pending(), 0)
        self.assertTrue(store.get_emoji("b")["vlm_processed"])
        self.assertTrue((root / "b.png").exists())
        manager.max_reg = 2
        self.assertEqual(await manager.register_pending(), 0)
        store.delete_emoji("a")
        store.upsert_emoji("a", "a.png")
        self.assertFalse(store.get_emoji("a")["vlm_processed"])

    async def test_replacement_does_not_unregister_on_failed_admission(self) -> None:
        root = Path(self.enterContext(TemporaryDirectory()))
        store = MemoryStore(root / "features.db")
        self.addCleanup(store.close)
        store.upsert_emoji("old", "old.png", registered=True)
        store.upsert_emoji("new", "new.png", content_tags=["猫"])
        manager = EmojiManager(store, root, max_reg=1, complete=AsyncMock())
        new = store.get_emoji("new")
        candidates = store.list_emojis(registered_only=True)
        for decision in ("不删除编号1", "DO NOT UNREGISTER number 1", "取消注册编号2", "跳过"):
            manager.complete.return_value = decision
            self.assertFalse(await manager.replace_an_emoji_by_llm(new, candidates))
        store.set_emoji_maintenance("new", banned=True)
        manager.complete.return_value = "取消注册编号1"
        self.assertFalse(await manager.replace_an_emoji_by_llm(new, candidates))
        self.assertTrue(store.get_emoji("old")["registered"])
        self.assertFalse(store.get_emoji("new")["registered"])
        store.set_emoji_maintenance("new", banned=False)
        self.assertTrue(await manager.replace_an_emoji_by_llm(new, candidates))
        self.assertTrue(store.get_emoji("old")["vlm_processed"])
        self.assertTrue(store.get_emoji("new")["registered"])

    async def test_review_and_registration_only_need_decision_model_at_capacity(self) -> None:
        root = Path(self.enterContext(TemporaryDirectory()))
        store = MemoryStore(root / "features.db")
        self.addCleanup(store.close)
        describer = AsyncMock(side_effect=['{"allowed":"false"}', '否', '{"allowed":true}'])
        manager = EmojiManager(store, root, describer=describer, max_reg=1, complete_ready=lambda: False,
                               content_filtration=True)
        self.assertFalse(await manager.review_emoji_for_registration(root / "a.png"))
        self.assertFalse(await manager.review_emoji_for_registration(root / "a.png"))
        store.upsert_emoji("a", "a.png", content_tags=["猫"])
        (root / "a.png").touch()
        self.assertEqual(await manager.register_pending(), 1)
        self.assertTrue(store.get_emoji("a")["registered"])

    async def test_save_serializes_same_image_and_restores_file_without_retagging(self) -> None:
        root = Path(self.enterContext(TemporaryDirectory()))
        store = MemoryStore(root / "features.db")
        self.addCleanup(store.close)
        data = BytesIO()
        Image.new("RGB", (1, 1), "red").save(data, format="PNG")
        payload = data.getvalue()
        digest = hashlib.sha256(payload).hexdigest()[:32]
        describer = AsyncMock(return_value='{"is_emoji":true,"emotion_tags":[],"content_tags":["红"]}')
        manager = EmojiManager(store, root / "cache", describer=describer)
        self.addAsyncCleanup(manager.shutdown)
        before = AsyncMock(return_value=True)
        store.hooks.listeners["emoji.receive.before_cache"].append(before)
        hashes = await asyncio.gather(*(manager.ensure_emoji_saved(payload) for _ in range(4)))
        await asyncio.gather(*manager._pending_description_tasks.values())
        self.assertEqual(hashes, [digest] * 4)
        before.assert_awaited_once_with(file_hash=digest)
        describer.assert_awaited_once()
        row = store.get_emoji(digest)
        self.assertFalse(row["registered"])
        self.assertEqual(row["content_tags"], ["红"])
        manager.path_of(row["path"]).unlink()
        store.set_emoji_no_file(digest, True)
        store.set_emoji_maintenance(digest, processed=True)
        await manager.ensure_emoji_saved(payload)
        restored = store.get_emoji(digest)
        self.assertTrue(restored["vlm_processed"])
        self.assertFalse(restored["no_file_flag"])
        self.assertEqual(restored["content_tags"], ["红"])
        self.assertEqual(manager.path_of(restored["path"]).read_bytes(), payload)
        describer.assert_awaited_once()
        with self.assertRaisesRegex(ValueError, "格式识别失败"):
            await manager.ensure_emoji_saved(b"not an image")
        self.assertFalse(list(manager.emoji_dir.glob("*.tmp")))
        self.assertEqual(len(store.list_emojis()), 1)

    async def test_directory_registration_attempts_one_file_per_round(self) -> None:
        root = Path(self.enterContext(TemporaryDirectory()))
        store = MemoryStore(root / "features.db")
        self.addCleanup(store.close)
        describer = AsyncMock(return_value='{"is_emoji":true,"emotion_tags":["好"],"content_tags":["猫"]}')
        manager = EmojiManager(store, root / "cache", describer=describer)
        self.addAsyncCleanup(manager.shutdown)
        for name in ("red", "blue"):
            Image.new("RGB", (1, 1), name).save(manager.emoji_dir / f"{name}.png")
        (manager.emoji_dir / "pending.tmp").touch()
        for expected in (1, 2):
            self.assertEqual(await manager.register_pending(), 1)
            self.assertEqual(len(store.list_emojis(registered_only=True)), expected)
            self.assertEqual(describer.await_count, expected)
        self.assertEqual(await manager.register_pending(), 0)
        for record in store.list_emojis():
            path = manager.path_of(record["path"])
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest()[:32], record["file_hash"])
            self.assertTrue(record["vlm_processed"])

    async def test_tag_only_backfill_and_concurrent_indexing(self) -> None:
        root = Path(self.enterContext(TemporaryDirectory()))
        store = MemoryStore(root / "features.db")
        self.addCleanup(store.close)
        (root / "cat.png").touch()
        store.upsert_emoji("a", "cat.png", registered=True)
        describer = AsyncMock(return_value='{"emotion_tags":["乐"],"content_tags":["猫"]}')
        manager = EmojiManager(store, root, describer=describer)
        await asyncio.gather(backfill_emoji_index(manager), backfill_emoji_index(manager))
        describer.assert_awaited_once()
        self.assertEqual(store.get_emoji("a")["content_tags"], ["猫"])
        self.assertFalse(store.emoji_vector_models("content"))
        manager.embed = AsyncMock(return_value=np.array([0., 1.]))
        manager.embed_model = "A"
        written = await asyncio.gather(backfill_emoji_index(manager), _index_emoji(manager, "a"))
        self.assertEqual(sum(written), 2)
        self.assertEqual(manager.embed.await_count, 2)
        self.assertEqual(store.emoji_vector_models("emotion"), {"a": "A"})
        self.assertEqual(store.emoji_vector_models("content"), {"a": "A"})

    async def test_backfill_preserves_edits_during_vision_request(self) -> None:
        root = Path(self.enterContext(TemporaryDirectory()))
        store = MemoryStore(root / "features.db")
        self.addCleanup(store.close)
        (root / "a.png").touch()
        store.upsert_emoji("a", "a.png", registered=True)

        async def describe(path: str, prompt: str) -> str:
            store.update_emoji_tags("a", content_tags=["人工"])
            return '{"emotion_tags":[],"content_tags":["猫"]}'

        manager = EmojiManager(store, root, describer=describe)
        await backfill_emoji_index(manager)
        self.assertEqual(store.get_emoji("a")["content_tags"], ["人工"])

    async def test_match_rechecks_registration_and_model_between_requests(self) -> None:
        root = Path(self.enterContext(TemporaryDirectory()))
        store = MemoryStore(root / "features.db")
        self.addCleanup(store.close)
        for key in ("cat", "dog"):
            store.upsert_emoji(key, key + ".png", registered=True, content_tags=[key])
            store.set_emoji_vector(key, "content", "A", np.array([1., 0.]))

        async def embed(text: str) -> np.ndarray:
            if text == "禁用":
                store.set_emoji_maintenance("cat", banned=True)
            else:
                manager.embed_model = "B"
            return np.array([1., 0.])

        manager = EmojiManager(store, root, embed=embed, embed_model="A")
        self.assertEqual((await match_emoji_description(manager, "", content="禁用"))["file_hash"], "dog")
        with self.assertRaisesRegex(ValueError, "模型配置发生变化"):
            await match_emoji_description(manager, "", content="换模型")

    async def test_two_axis_match_excludes_edited_and_incomplete_candidates(self) -> None:
        root = Path(self.enterContext(TemporaryDirectory()))
        store = MemoryStore(root / "features.db")
        self.addCleanup(store.close)
        for key in ("edited", "incomplete", "valid"):
            store.upsert_emoji(key, key + ".png", registered=True, emotion_tags=["乐"], content_tags=[key])
            for axis in ("emotion", "content"):
                store.set_emoji_vector(key, axis, "A", np.array([0., 1.] if key == "valid" else [1., 0.]))

        async def embed(text: str) -> np.ndarray:
            if text == "画面":
                store.update_emoji_tags("edited", content_tags=["新画面"])
                store.update_emoji_tags("incomplete", content_tags=["incomplete"])
                for key in ("edited", "incomplete"):
                    store.set_emoji_vector(key, "emotion", "A", np.array([1., 0.]))
                store.set_emoji_vector("edited", "content", "A", np.array([1., 0.]))
            return np.array([1., 0.])

        manager = EmojiManager(store, root, embed=embed, embed_model="A")
        result = await match_emoji_description(manager, "开心", content="画面")
        self.assertEqual(result, store.get_emoji("valid"))

    async def test_model_reload_replaces_both_axes_without_retaining_old_vectors(self) -> None:
        root = Path(self.enterContext(TemporaryDirectory()))
        store = MemoryStore(root / "features.db")
        self.addCleanup(store.close)
        store.upsert_emoji("one", "one.png", registered=True, emotion_tags=["乐"], content_tags=["猫"])
        embed = AsyncMock(return_value=np.array([1., 0.]))
        manager = EmojiManager(store, root, embed=embed, embed_model="A")
        self.assertEqual(await backfill_emoji_index(manager), 2)
        manager.reload_runtime_config(embed_model="B", describer=None)
        embed.return_value = np.array([0., 0., 1.])
        self.assertEqual(await backfill_emoji_index(manager), 2)
        self.assertEqual(await backfill_emoji_index(manager), 0)
        self.assertEqual(embed.await_count, 4)
        for axis in ("content", "emotion"):
            self.assertFalse(store.emoji_vectors(axis, "A"))
            np.testing.assert_array_equal(store.emoji_vectors(axis, "B")["one"], [0., 0., 1.])

    async def test_emoji_index_rejects_stale_labels_and_vectors(self) -> None:
        root = Path(self.enterContext(TemporaryDirectory()))
        store = MemoryStore(root / "features.db")
        self.addCleanup(store.close)
        store.upsert_emoji("a", "a.png", content_tags=["猫"], registered=True)
        entered = asyncio.Event()
        release = asyncio.Event()

        async def embed(text: str) -> np.ndarray:
            entered.set()
            await release.wait()
            return np.array([1., 0.])

        manager = EmojiManager(store, root, embed=embed, embed_model="A")
        task = asyncio.create_task(_index_emoji(manager, "a"))
        await entered.wait()
        store.update_emoji_tags("a", content_tags=["狗"])
        release.set()
        self.assertEqual(await task, 0)
        self.assertFalse(store.emoji_vector_models("content"))
        self.assertEqual(await backfill_emoji_index(manager), 1)
        self.assertEqual(await backfill_emoji_index(manager), 0)
        self.assertEqual((await match_emoji_description(manager, "", content="狗"))["file_hash"], "a")
        manager.embed_model = "B"
        self.assertFalse(store.emoji_vectors("content", "B"))
        store.update_emoji_tags("a", emotion_tags=["开心"], content_tags=[])
        self.assertFalse(store.emoji_vector_models("content"))
        self.assertEqual(await backfill_emoji_index(manager), 1)
        self.assertEqual(store.emoji_vector_models("emotion"), {"a": "B"})

    async def test_shutdown_cancels_running_and_queued_emoji_indexes(self) -> None:
        root = Path(self.enterContext(TemporaryDirectory()))
        store = MemoryStore(root / "features.db")
        self.addCleanup(store.close)
        entered = asyncio.Event()
        release = asyncio.Event()

        async def embed(text: str) -> np.ndarray:
            entered.set()
            await release.wait()
            return np.array([1., 0.])

        manager = EmojiManager(store, root, embed=embed, embed_model="A")
        for key in ("one", "two"):
            store.upsert_emoji(key, key + ".png", content_tags=[key], registered=True)
        schedule_emoji_index(manager, "one")
        await asyncio.wait_for(entered.wait(), 3)
        store.update_emoji_tags("one", content_tags=["改名"])
        schedule_emoji_index(manager, "one")
        schedule_emoji_index(manager, "two")
        tasks = list(manager._pending_indexes.values())
        await manager.shutdown()
        self.assertEqual(len(tasks), 2)
        self.assertTrue(all(task.cancelled() for task in tasks))
        self.assertFalse(manager._pending_indexes)
        self.assertFalse(manager._index_requests)
        self.assertFalse(store.emoji_vector_models("content"))

    async def test_emoji_index_uses_attempt_budget_and_rolls_over(self) -> None:
        root = Path(self.enterContext(TemporaryDirectory()))
        store = MemoryStore(root / "features.db")
        self.addCleanup(store.close)
        for key in "abc":
            store.upsert_emoji(key, key + ".png", content_tags=[key], registered=True)
        embed = AsyncMock(side_effect=[None, np.array([1., 0.]), np.array([0., 1.]), np.array([1., 1.])])
        manager = EmojiManager(store, root, embed=embed, embed_model="model")
        self.assertEqual(await backfill_emoji_index(manager, limit=1), 0)
        self.assertEqual(await backfill_emoji_index(manager, limit=2), 2)
        self.assertEqual(await backfill_emoji_index(manager, limit=1), 1)
        self.assertEqual([call.args[0] for call in embed.await_args_list], ["a", "b", "c", "a"])

    async def test_startup_integrity_runs_before_emoji_backfill(self) -> None:
        root = Path(self.enterContext(TemporaryDirectory()))
        store = MemoryStore(root / "features.db")
        self.addCleanup(store.close)
        manager = EmojiManager(store, root / "cache")
        kept = manager.emoji_dir / "kept.png"
        kept.touch()
        store.upsert_emoji("gone", "gone.png", content_tags=["猫"], registered=True)
        store.upsert_emoji("kept", kept.name, content_tags=["狗"], registered=True)
        at_backfill = asyncio.get_running_loop().create_future()

        async def backfill(_manager: EmojiManager) -> int:
            at_backfill.set_result(store.get_emoji("gone"))
            return 0

        self.enterContext(patch("maibot.src.emoji_system.semantic_match.backfill_emoji_index", backfill))
        task = asyncio.create_task(manager.periodic_emoji_maintenance())
        self.assertIsNone(await asyncio.wait_for(at_backfill, 3))
        self.assertIsNotNone(store.get_emoji("kept"))
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task

    async def test_emoji_cache_cleanup_protects_external_and_registered_files(self) -> None:
        root = Path(self.enterContext(TemporaryDirectory()))
        store = MemoryStore(root / "features.db")
        self.addCleanup(store.close)
        manager = EmojiManager(store, root / "cache")
        registered = manager.emoji_dir / "shared.png"
        external = root / "external.png"
        expired = manager.emoji_dir / "expired.png"
        for path in (registered, external, expired):
            path.touch()
        old_time = time.time() - 2 * 86400
        orphan = manager.emoji_dir / "untracked.GIF"
        orphan.write_bytes(b"gone")
        os.utime(orphan, (old_time, old_time))
        with patch("maibot.src.storage.store.time.time", return_value=old_time):
            store.upsert_emoji("a", registered.name, registered=True)
            store.upsert_emoji("b", registered.name)
            store.upsert_emoji("c", str(external))
            store.upsert_emoji("d", expired.name)
            store.upsert_emoji("e", "banned.png")
            store.set_emoji_maintenance("e", banned=True)
        config = EmojiCacheCleanupConfig(emoji_file_retention_days=1, no_file_record_retention_days=7)
        result = run_emoji_cache_cleanup(manager, config)
        self.assertEqual(result.removed_files, 1)
        self.assertEqual(result.removed_orphan_files, 1)
        self.assertEqual(result.removed_orphan_bytes, 4)
        self.assertEqual(result.marked_no_file_records, 1)
        self.assertTrue(registered.exists())
        self.assertTrue(external.exists())
        self.assertFalse(expired.exists())
        self.assertTrue(store.get_emoji("d")["no_file_flag"])
        expired.touch()
        result = run_emoji_cache_cleanup(manager, config)
        self.assertEqual(result.restored_file_flags, 1)
        self.assertFalse(store.get_emoji("d")["no_file_flag"])
        config.no_file_record_retention_days = 1
        result = run_emoji_cache_cleanup(manager, config)
        self.assertEqual(result.removed_records, 1)
        self.assertIsNone(store.get_emoji("d"))
        self.assertTrue(store.get_emoji("e")["is_banned"])
