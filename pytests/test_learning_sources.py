"""按真实消息检查学习素材、来源过滤和批次边界。"""

from astrbot.api.event import MessageChain
from astrbot.api.message_components import At, Plain
from astrbot.api.star import StarTools
from dataclasses import replace
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, MagicMock, patch
import asyncio
import json

from maibot.astrbot_compat.event.person_view import to_session_message
from maibot.main import MaiBot
from maibot.src.chat.message_receive.message import MessageInfo, SessionMessage, UserInfo
from maibot.src.common.data_models.message_component_data_model import MessageSequence
from maibot.src.common.utils.utils_learning import LearningScope
from maibot.src.config.config import global_config
from maibot.src.learners.learning_text import extract_learning_text
from maibot.src.learners.pending_learning_buffer import PendingLearningBuffer
from maibot.src.services.message_word_frequency_service import load_high_frequency_terms


CHAT = "Mock:GroupMessage:A"


class LearningSourceTest(IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        directory = self.enterContext(TemporaryDirectory())
        self.enterContext(patch.object(StarTools, "get_data_dir", return_value=directory))
        self.enterContext(patch("maibot.src.chat.message_receive.bot.is_command_message", new=AsyncMock(return_value=False)))
        self.context = MagicMock()
        self.context.get_all_embedding_providers.return_value = []
        self.plugin = MaiBot(self.context, {"webui_config": {
            "nickname": "同名", "memory_enabled": False,
            "features_expression_min_messages": 2, "features_jargon_min_messages": 3,
            "features_expression_self_reflect": False, "features_learning_blacklist": "Mock|42",
        }})
        self.addAsyncCleanup(self.plugin.terminate)

    async def test_sources_before_forward_expansion(self) -> None:
        event = MagicMock(unified_msg_origin=CHAT)
        event.message_obj.message_id = "real-id"
        event.message_obj.raw_message = {"sender": {"card": "甲"}}
        event.get_sender_name.return_value = "同名"
        event.get_platform_name.return_value = "Mock"
        event.get_self_id.return_value = "99"
        event.get_group_id.return_value = "A"
        event.get_message_str.return_value = "本人发言 转发他人发言"
        components = [At(qq="11"), Plain("本人发言")]
        event.get_messages.return_value = components
        self.assertEqual(extract_learning_text(to_session_message(event).raw_message), "本人发言")
        with patch("maibot.astrbot_compat.event.receive.expand_forward_components", new=AsyncMock(
            side_effect=lambda _: components.append(Plain("转发他人发言"))
        )):
            for sender in ("99", "42", "11", "11"):
                event.get_sender_id.return_value = sender
                event.message_obj.message_id = "source-" + sender
                await self.plugin.on_feature_message(event)
                components.pop()
        for buffer in (self.plugin._expression_buffer, self.plugin._jargon_buffer):
            batch = buffer[CHAT].snapshot()
            self.assertEqual(len(batch), 1)
            self.assertEqual((batch[0].platform, batch[0].message_id, batch[0].sender_id), ("Mock", "source-11", "11"))
            self.assertEqual(batch[0].processed_plain_text, "本人发言")

    async def test_frequency_batch_keeps_pre_expansion_text_and_original_session(self) -> None:
        event = MagicMock(unified_msg_origin=CHAT)
        event.message_obj.message_id = "one"
        event.get_platform_name.return_value = "Mock"
        event.get_group_id.return_value = "A"
        event.get_sender_id.return_value = "11"
        event.get_self_id.return_value = "99"
        event.get_message_str.return_value = "alpha alpha expanded expanded"
        components = [Plain("alpha"), At(qq="21"), Plain("alpha")]
        event.get_messages.return_value = components
        with patch("maibot.astrbot_compat.event.receive.expand_forward_components", new=AsyncMock(
            side_effect=lambda _: components.append(Plain("expanded expanded"))
        )):
            await self.plugin.on_feature_message(event)
        batch = self.plugin._frequency_buffer[CHAT].snapshot()
        self.assertEqual(len(batch), 1)
        batch[0].processed_plain_text = "rendered rendered"
        self.plugin._frequency_buffer[CHAT].extend([replace(batch[0], message_id="two", session_id="other")])
        await self.plugin._run_learning(CHAT)
        self.assertEqual(load_high_frequency_terms(self.plugin.feature_store, CHAT), {"alpha": {"count": 2, "rank": 1}})
        self.assertFalse(load_high_frequency_terms(self.plugin.feature_store, "other"))
        self.assertEqual(len(self.plugin._frequency_buffer[CHAT]), 0)

    async def test_jargon_threshold_counts_only_user_text_before_scheduling(self) -> None:
        event = MagicMock(unified_msg_origin=CHAT)
        event.get_self_id.return_value = "99"
        sent = self.plugin.runtime_of(CHAT).record_sent_message(event, MessageChain(chain=[Plain("自己"), At(qq="11")]))
        user = SessionMessage(
            session_id=CHAT, message_id="one", platform="Mock", message_info=MessageInfo(UserInfo("11", "甲")),
            raw_message=MessageSequence([]).text("飞花"), processed_plain_text="飞花",
        )
        learner = self.plugin.jargon_learner
        learner.provider = AsyncMock(return_value="[]")
        with patch.object(global_config.expression, "min_messages", 20):
            for message in (
                user, sent, replace(user, is_notify=True, message_id="notice"),
                replace(user, message_id="echo", bot_user_id="11"), replace(user, session_id="other", message_id="foreign"),
                replace(user, message_id="ref", raw_message=MessageSequence([]).text("<jargon>参考")),
                replace(user, message_id="media", raw_message=MessageSequence([]).image(b"img", content="图片描述")),
                replace(user, message_id="two"),
            ):
                self.plugin._buffer_learning(CHAT, message)
            self.assertNotIn(CHAT, self.plugin._learn_tasks)
            self.assertEqual([item.message_id for item in self.plugin._jargon_buffer[CHAT].snapshot()], ["one", "two"])
            self.assertEqual([item.message_id for item in self.plugin._expression_buffer[CHAT].snapshot()],
                             ["one", sent.message_id, "echo", "ref", "two"])
            self.assertEqual([item.message_id for item in self.plugin._frequency_buffer[CHAT].snapshot()],
                             ["one", "ref", "two"])
            self.assertEqual(extract_learning_text(sent.raw_message), "自己")
            self.plugin._buffer_learning(CHAT, replace(user, message_id="three"))
            await self.plugin._learn_tasks[CHAT]
        self.assertEqual(len(learner.provider.await_args.kwargs["contexts"]), 3)
        self.assertEqual(len(self.plugin._jargon_buffer[CHAT]), 0)

    async def test_learning_requests_and_source_checks_use_same_top_level_text(self) -> None:
        raw = MessageSequence([]).text("飞花").image(b"img", content="图片描述").text("再见")
        message = SessionMessage(
            session_id=CHAT, message_id="one", platform="Mock", message_info=MessageInfo(UserInfo("11", "甲")),
            raw_message=raw, processed_plain_text="转发词 [图片]",
        )
        media = replace(message, message_id="media", raw_message=MessageSequence([]).image(b"img", content="图片描述"))
        jargon = self.plugin.jargon_learner
        jargon.provider = AsyncMock(return_value='[{"content":"飞花","id":"1"},{"content":"转发词","id":"1"}]')
        report = await jargon.learn(CHAT, [media, message])
        self.assertEqual(report.saved, 1)
        self.assertEqual(jargon.provider.await_args.kwargs["contexts"], [
            {"role": "user", "content": '<message id="1" user="甲">\n飞花 再见'},
        ])
        jargon_id = jargon.jargon_miner.cache[CHAT, "飞花"]
        self.assertEqual(self.plugin.feature_store.jargon_sources(jargon_id, CHAT), [{"message_id": "one", "body": "飞花 再见"}])
        expression = self.plugin.expression_learner
        expression.provider = AsyncMock(return_value='[{"situation":"告别","style":"回聊","id":"2"}]')
        report = await expression.learn(CHAT, [media, message], reflect=False)
        self.assertEqual(report.written, 1)
        self.assertEqual(expression.provider.await_args.kwargs["contexts"], [
            {"role": "user", "content": "[id:2]\n[speaker:USER]\n[name:甲]\n[content]\n飞花 再见"},
        ])
        self.assertIs(message.raw_message, raw)
        self.assertEqual(message.processed_plain_text, "转发词 [图片]")
        self.assertEqual(len(raw.components), 3)

    async def test_independent_batches_during_request(self) -> None:
        model = MagicMock()
        messages = [SessionMessage(session_id=CHAT, message_id=str(i), platform="Mock", message_info=MessageInfo(UserInfo(str(i), "甲")),
                                   raw_message=MessageSequence([]).text(f"飞花第{i}次")) for i in range(4)]
        entered = asyncio.Event()
        release = asyncio.Event()
        responses = iter(['[{"situation":"告别","style":"回聊","id":"2"}]',
                          '[{"content":"飞花","id":"1"},{"content":"乱词","id":"2"}]', '[]'])

        async def complete(**kwargs):
            entered.set()
            await release.wait()
            return SimpleNamespace(completion_text=next(responses))

        model.text_chat = AsyncMock(side_effect=complete)
        with patch.object(MaiBot, "_provider", return_value=model):
            for message in messages[:2]:
                self.plugin._buffer_learning(CHAT, message)
            await asyncio.wait_for(entered.wait(), 3)
            for message in messages[2:]:
                self.plugin._buffer_learning(CHAT, message)
            release.set()
            while CHAT in self.plugin._learn_tasks:
                task = self.plugin._learn_tasks[CHAT]
                await asyncio.wait_for(task, 3)
                self.assertIsNot(task, self.plugin._learn_tasks.get(CHAT))
        batches = [call.kwargs["contexts"] for call in model.text_chat.await_args_list]
        self.assertEqual([len(batch) for batch in batches], [2, 4, 2])
        self.assertTrue(all(item["role"] == "user" for batch in batches for item in batch))
        self.assertEqual(batches[1][0]["content"], '<message id="1" user="甲">\n飞花第0次')
        self.assertIn("[id:1]\n[speaker:USER]\n[name:甲]\n[content]\n飞花第2次", batches[-1][0]["content"])
        self.assertEqual([x["style"] for x in self.plugin.feature_store.list_expressions(CHAT)], ["回聊"])
        self.assertEqual([x["content"] for x in self.plugin.feature_store.list_jargons(CHAT)], ["飞花"])

    async def test_expression_failure_does_not_block_jargon_or_the_next_batch(self) -> None:
        messages = [SessionMessage(session_id=CHAT, message_id=str(i)) for i in range(4)]
        expression = self.plugin.expression_learner
        jargon = self.plugin.jargon_learner

        async def learn(session_id, batch, *, reflect):
            if batch == messages[:2]:
                self.plugin._expression_buffer[session_id].extend(messages[2:])
                raise RuntimeError("表达模型不可用")
            return MagicMock()

        expression.learn = AsyncMock(side_effect=learn)
        jargon.learn = AsyncMock()
        self.plugin._expression_buffer[CHAT].extend(messages[:2])
        self.plugin._jargon_buffer[CHAT].extend(messages)
        self.plugin._schedule_learning(CHAT)
        await self.plugin._learn_tasks[CHAT]
        if CHAT in self.plugin._learn_tasks:
            await self.plugin._learn_tasks[CHAT]
        jargon.learn.assert_awaited_once_with(CHAT, messages)
        self.assertEqual([call.args[1] for call in expression.learn.await_args_list], [messages[:2], messages[2:]])
        self.assertNotIn(CHAT, self.plugin._learn_tasks)

    def test_bounded_by_message_id(self) -> None:
        buffer = PendingLearningBuffer(lambda item: item.message_id)
        buffer.extend(SessionMessage(message_id=str(i)) for i in range(102))
        self.assertEqual((len(buffer), buffer.dropped_count), (100, 2))
        self.assertEqual(buffer.snapshot()[0].message_id, "2")

    def test_learning_wildcards_apply_per_field(self) -> None:
        for group in ("expression", "jargon"):
            scope = LearningScope({f"features_{group}_learning_list": (
                "*:*|group|false|false\nMock:*|group|true|false\n*:A|group|false|true\n"
                "Mock:GroupMessage:B|group|true|true\n*|private|true|true"
            )})
            for session, expected in ((CHAT, (False, True)), ("Mock:GroupMessage:B", (True, True)),
                                      ("Mock:GroupMessage:C", (True, False)), ("Other:GroupMessage:C", (False, False)),
                                      ("Mock:FriendMessage:A", (True, True))):
                with self.subTest(group=group, session=session):
                    self.assertEqual((scope.learn_enabled(group, session), scope.use_enabled(group, session)), expected)

    async def test_jargon_candidates_use_sources_not_output_limits(self) -> None:
        words = [f"黑话{i:02d}" for i in range(30)] + ["这是一条来自原消息的超长黑话候选"]
        message = SessionMessage(session_id=CHAT, message_id="1", platform="Mock", message_info=MessageInfo(UserInfo("11", "甲")),
                                 raw_message=MessageSequence([]).text(" ".join(words)))
        learner = self.plugin.jargon_learner
        entries = [{"content": word, "id": "1"} for word in [*words, words[0], "没出现的词", "黑"]]
        learner.provider = AsyncMock(return_value=json.dumps(entries, ensure_ascii=False))
        report = await learner.learn(CHAT, [message])
        self.assertEqual((report.parsed, report.accepted, report.saved), (34, 31, 31))
        self.assertEqual({row["content"] for row in self.plugin.feature_store.list_jargons(CHAT)}, set(words))

    async def test_known_jargon_uses_only_recent_live_local_entries(self) -> None:
        learner = self.plugin.jargon_learner
        learner.provider = AsyncMock(side_effect=['[{"content":"飞花","id":"1"}]', '[]', '[]', '[]'])
        message = SessionMessage(session_id=CHAT, message_id="1", platform="Mock", message_info=MessageInfo(UserInfo("11", "甲")),
                                 raw_message=MessageSequence([]).text("飞花"))
        self.assertEqual((await learner.learn(CHAT, [message])).saved, 1)
        self.assertEqual((await learner.learn("other", [replace(message, session_id="other")])).accepted, 0)
        self.assertEqual((await learner.learn(CHAT, [message])).updated, 1)
        self.plugin.feature_store.delete_jargons([learner.jargon_miner.cache[CHAT, "飞花"]])
        self.assertEqual((await learner.learn(CHAT, [message])).accepted, 0)
        self.assertNotIn((CHAT, "飞花"), learner.jargon_miner.cache)

    async def test_expression_filters_by_original_message_id(self) -> None:
        messages = [SessionMessage(session_id=CHAT, message_id=str(i), platform="Mock", message_info=MessageInfo(UserInfo(str(i), "甲")),
                                   raw_message=MessageSequence([]).text(text), is_bot=i == 2)
                    for i, text in enumerate(("", "再见", "自己", "[图片]", "[表情包]"), start=0)]
        learner = self.plugin.expression_learner
        entries = [{"situation": "告别", "style": "使用回聊", "id": source_id} for source_id in ("2", "2")]
        entries.extend({"situation": "告别", "style": "错误", "id": source_id}
                       for source_id in ("0", "1", "3", "4", "5", "6", "²"))
        entries.extend({"situation": "告别", "style": style, "id": "2"} for style in ("同名", "ALIAS", "SELF"))
        learner.provider = AsyncMock(return_value=json.dumps(entries, ensure_ascii=False))
        with patch.object(global_config.bot, "alias_names", ["alias"]):
            report = await learner.learn(CHAT, messages, reflect=False)
        self.assertEqual((report.passed, report.written), (1, 1))
        self.assertIn("[id:2]", learner.provider.await_args.kwargs["contexts"][0]["content"])
        self.assertEqual(self.plugin.feature_store.list_expressions(CHAT)[0]["style"], "回聊")

    async def test_expression_merges_normalized_style_without_replacing_human_review(self) -> None:
        learner = self.plugin.expression_learner
        learner.store.upsert_expression(CHAT, "告别", "使用回聊", checked=True, modified_by="user")
        learner.provider = AsyncMock(return_value=json.dumps([{"situation": "告别", "style": "回聊", "id": "1"}]))
        message = SessionMessage(session_id=CHAT, message_id="m", platform="Mock", message_info=MessageInfo(UserInfo("11", "甲")),
                                 raw_message=MessageSequence([]).text("回聊"))
        sync = AsyncMock()
        with patch.object(global_config.expression, "use_vector_expression", True), patch.object(learner.vector_service, "sync_expressions", sync):
            report = await learner.learn(CHAT, [message], reflect=False)
        self.assertEqual((report.written, report.new), (1, 0))
        row, = learner.store.list_expressions(CHAT)
        self.assertEqual((row["style"], row["weight"], row["checked"], row["modified_by"]), ("使用回聊", 1.5, 1, "user"))
        sync.assert_awaited_once_with([row])

    async def test_expression_request_skips_foreign_and_notify_and_keeps_self_context_only(self) -> None:
        learner = self.plugin.expression_learner
        learner.provider = AsyncMock(return_value=json.dumps([
            {"situation": "告别", "style": "回聊", "id": "1"}, {"situation": "告别", "style": "拜拜", "id": "2"},
        ]))
        item = SessionMessage(session_id=CHAT, message_id="m", platform="Mock", message_info=MessageInfo(UserInfo("11", "甲")),
                              raw_message=MessageSequence([]).text("回聊"))
        bot = replace(item, message_id="bot", bot_user_id="11", raw_message=MessageSequence([]).text("拜拜"))
        await learner.learn(CHAT, [bot, replace(item, is_notify=True)], reflect=False)
        learner.provider.assert_not_awaited()
        report = await learner.learn(CHAT, [
            replace(item, session_id="Mock:GroupMessage:B"), replace(item, is_notify=True), item, bot,
        ], reflect=False)
        self.assertEqual(report.written, 1)
        self.assertEqual([row["style"] for row in self.plugin.feature_store.list_expressions(CHAT)], ["回聊"])
        self.assertEqual(learner.provider.await_args.kwargs["contexts"], [
            {"role": "user", "content": "[id:1]\n[speaker:USER]\n[name:甲]\n[content]\n回聊"},
            {"role": "user", "content": "[id:2]\n[speaker:SELF]\n[name:甲]\n[content]\n拜拜"},
        ])

    async def test_reload_excludes_queued_and_inflight_sources(self) -> None:
        msg = SessionMessage(session_id=CHAT, message_id="first", platform="Mock", message_info=MessageInfo(UserInfo("11", "甲")),
                             raw_message=MessageSequence([]).text("飞花"))
        self.plugin._buffer_learning(CHAT, msg)
        learner = self.plugin.jargon_learner
        expression = self.plugin.expression_learner
        gate = asyncio.Event()
        calls = []

        async def predict(prompt, **kwargs):
            calls.append(kwargs)
            await gate.wait()
            return '[{"content":"飞花","id":"1"},{"situation":"告别","style":"回聊","id":"1"}]'

        learner.provider = expression.provider = predict
        pending = asyncio.gather(learner.learn(CHAT, [msg]), expression.learn(CHAT, [msg], reflect=False))
        await asyncio.sleep(0)
        self.assertEqual(len(calls), 2)
        with patch.dict(self.plugin.settings._config["webui_config"], features_learning_blacklist="Mock|11"):
            self.plugin.reload_settings()
            gate.set()
            jargon, style = await pending
            self.assertEqual((jargon.accepted, style.written), (0, 0))
            for buffer in (self.plugin._expression_buffer, self.plugin._jargon_buffer, self.plugin._frequency_buffer):
                self.assertEqual(len(buffer[CHAT]), 0)

    async def test_jargon_source_metadata_and_evidence(self) -> None:
        messages = [SessionMessage(session_id=CHAT, message_id=str(i), platform="Mock", message_info=MessageInfo(UserInfo(uid, '甲"乙', "群名片")),
                                   raw_message=MessageSequence([]).text(text), is_bot=i == 0)
                    for i, (uid, text) in enumerate((("99", "机器人"), ("42", "禁学"), ("2", "<jargon>参考"), ("3", "飞花")))]
        learner = self.plugin.jargon_learner
        learner.provider = AsyncMock(return_value='[{"content":"飞花","id":"1"}]')
        report = await learner.learn(CHAT, messages)
        self.assertEqual(report.saved, 1)
        self.assertEqual(learner.provider.await_args.kwargs["contexts"], [
            {"role": "user", "content": '<message id="1" user="甲&quot;乙">\n飞花'},
        ])
        jargon_id = learner.jargon_miner.cache[CHAT, "飞花"]
        self.assertEqual(self.plugin.feature_store.jargon_sources(jargon_id, CHAT), [{"message_id": "3", "body": "飞花"}])

    async def test_jargon_windows_merge_duplicate_terms_without_joining_unrelated_conversations(self) -> None:
        learner = self.plugin.jargon_learner
        learner.provider = AsyncMock(return_value=json.dumps([
            {"content": "飞花", "id": source} for source in ("1", "1", "10")
        ]))
        messages = [SessionMessage(
            session_id=CHAT, message_id=str(i), platform="Mock", message_info=MessageInfo(UserInfo("11", "甲")),
            raw_message=MessageSequence([]).text("飞花" if i in (0, 9) else f"第{i}句"),
        ) for i in range(10)]
        report = await learner.learn(CHAT, messages)
        self.assertEqual((report.parsed, report.accepted, report.saved), (3, 1, 1))
        miner = learner.jargon_miner
        row = self.plugin.feature_store.get_jargon(miner.cache[CHAT, "飞花"])
        self.assertEqual(row["count"], 1)
        groups = json.loads(row["evidence_messages"])
        self.assertEqual([[ref["message_id"] for ref in group] for group in groups],
                         [["0", "1", "2", "3"], ["6", "7", "8", "9"]])
        self.assertEqual(miner._load_evidence_contexts(CHAT, row), [
            "[1] 飞花\n[2] 第1句\n[3] 第2句\n[4] 第3句", "[1] 第6句\n[2] 第7句\n[3] 第8句\n[4] 飞花",
        ])
        self.assertEqual(miner._load_evidence_contexts("Mock:GroupMessage:B", row), [])
        groups[0][1]["message_id"] = "missing"
        row["evidence_messages"] = json.dumps(groups)
        self.assertEqual(miner._load_evidence_contexts(CHAT, row), ["[1] 第6句\n[2] 第7句\n[3] 第8句\n[4] 飞花"])

    async def test_jargon_excludes_notifications_foreign_sessions_and_self_before_numbering(self) -> None:
        learner = self.plugin.jargon_learner
        learner.provider = AsyncMock(return_value='[{"content":"飞花","id":"1"}]')
        item = SessionMessage(session_id=CHAT, message_id="1", platform="Mock", message_info=MessageInfo(UserInfo("11", "甲")),
                              raw_message=MessageSequence([]).text("飞花"))
        report = await learner.learn(CHAT, [
            replace(item, is_notify=True, raw_message=MessageSequence([]).text("通知")),
            replace(item, session_id="Mock:GroupMessage:B", raw_message=MessageSequence([]).text("别的群")),
            replace(item, bot_user_id="11", raw_message=MessageSequence([]).text("我自己")), item, item,
        ])
        self.assertEqual(report.saved, 1)
        self.assertEqual(learner.provider.await_args.kwargs["contexts"], [
            {"role": "user", "content": '<message id="1" user="甲">\n飞花'},
        ])

    async def test_legacy_jargon_evidence_stays_separate_when_adding_new_groups(self) -> None:
        learner = self.plugin.jargon_learner
        store = self.plugin.feature_store
        old = store.upsert_jargon(CHAT, "飞花", evidence=["旧片段"], sources=[("1", "旧来源")])
        learner.provider = AsyncMock(return_value='[{"content":"飞花","id":"1"}]')
        message = SessionMessage(session_id=CHAT, message_id="2", platform="Mock", message_info=MessageInfo(UserInfo("11", "甲")),
                                 raw_message=MessageSequence([]).text("飞花"))
        await learner.learn(CHAT, [message])
        row = store.get_jargon(old["id"])
        self.assertEqual(learner.jargon_miner._load_evidence_contexts(CHAT, row), [
            "[1] 旧片段", "[1] 旧来源", "[1] 飞花",
        ])

    async def test_inference_thresholds_retry_and_manual_edit(self) -> None:
        store = self.plugin.feature_store
        miner = self.plugin.jargon_learner.jargon_miner
        for _ in range(4):
            row = store.upsert_jargon(CHAT, "飞花", sources=[("1", "飞花好吃")])
        self.assertTrue(miner._should_infer_meaning(row))
        await miner.infer_meaning(CHAT, row, AsyncMock(return_value=""))
        self.assertEqual(store.get_jargon(row["id"])["last_inference_count"], 0)
        await miner.infer_meaning(CHAT, row, AsyncMock(return_value='{"no_info":true}'))
        self.assertEqual(store.get_jargon(row["id"])["last_inference_count"], 4)
        for _ in range(4):
            row = store.upsert_jargon(CHAT, "飞花", sources=[("2", "飞花是水果")])
        model = AsyncMock(side_effect=['{"meaning":"橙子"}', '{"meaning":"飘落的花"}', '{"is_similar":false}'])
        await miner.infer_meaning(CHAT, row, model)
        self.assertEqual(model.await_count, 3)
        latest = store.get_jargon(row["id"])
        self.assertEqual((latest["meaning"], latest["is_jargon"], latest["last_inference_count"]), ("橙子", 1, 8))
        self.assertFalse(miner._should_infer_meaning(latest))
        store.update_jargon(row["id"], "手工", created_by="manual")
        await miner.infer_meaning(CHAT, row, model)
        self.assertEqual(store.get_jargon(row["id"])["meaning"], "手工")

    async def test_final_jargon_inference_marks_complete(self) -> None:
        store = self.plugin.feature_store
        miner = self.plugin.jargon_learner.jargon_miner
        for _ in range(100):
            row = store.upsert_jargon(CHAT, "飞花", sources=[("1", "飞花好吃")])
        model = AsyncMock(side_effect=['{"meaning":"橙子"}', '{"meaning":"飘落的花"}', '{"is_similar":false}'])
        await miner.infer_meaning(CHAT, row, model)
        latest = store.get_jargon(row["id"])
        self.assertEqual((latest["is_complete"], latest["last_inference_count"]), (1, 100))
        self.assertFalse(miner._should_infer_meaning(latest))
