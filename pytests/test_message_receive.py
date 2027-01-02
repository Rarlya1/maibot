"""入站处理、聊天流恢复、引用回查与命令边界。"""

from astrbot.api.event import MessageChain
from astrbot.api.message_components import Plain, Record, Reply
from astrbot.api.star import StarTools
from dataclasses import replace
from datetime import datetime
from sqlalchemy.orm import sessionmaker
from sqlmodel import Session, create_engine, select
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, MagicMock, patch
import asyncio
import re

from maibot.astrbot_compat.core.entries import prepare_entry
from maibot.astrbot_compat.utils.sent_messages import record_send_result
from maibot.main import MaiBot
from maibot.src.chat.message_receive import ChatManager
from maibot.src.chat.message_receive.message import (
    GroupInfo, MessageInfo, MessageSequence, SessionMessage, UserInfo, get_command_text,
)
from maibot.src.common.data_models.message_component_data_model import (
    AtComponent, ForwardComponent, ForwardNodeComponent, ReplyComponent, TextComponent,
)
from maibot.src.common.database import database
from maibot.src.common.database.database import get_db_session
from maibot.src.common.database.database_model import Messages
from maibot.src.common.utils.utils_message import MessageFilter
from maibot.src.config.config import global_config
from maibot.src.plugin_runtime.component_query import CommandInfo
from maibot.src.services.chat_migration_gate import chat_migration_gate


class MessageReceiveTest(IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        directory = self.enterContext(TemporaryDirectory())
        self.enterContext(patch.object(StarTools, "get_data_dir", return_value=directory))
        engine = create_engine(f"sqlite:///{directory}/MaiBot.db")
        self.addCleanup(engine.dispose)
        self.enterContext(patch.multiple(
            database, engine=engine, _db_initialized=False,
            SessionLocal=sessionmaker(bind=engine, class_=Session, expire_on_commit=False),
        ))
        self.command = self.enterContext(patch("maibot.src.chat.message_receive.bot.is_command_message", return_value=False))
        context = MagicMock()
        context.get_all_embedding_providers.return_value = []
        self.plugin = MaiBot(context, {"webui_config": {"memory_enabled": False}})
        self.addAsyncCleanup(self.plugin.terminate)
        self.extras = {}
        self.event = event = MagicMock(unified_msg_origin="receive:GroupMessage:101", created_at=1723000001.25)
        event.get_extra.side_effect = lambda key=None, default=None: self.extras if key is None else self.extras.get(key, default)
        event.set_extra.side_effect = self.extras.__setitem__
        event.get_self_id.return_value = "99"
        event.get_group_id.return_value = "101"
        event.get_sender_id.return_value = "11"
        event.get_sender_name.return_value = "甲"
        event.get_platform_name.return_value = "receive"
        event.get_message_str.return_value = "原话"
        event.get_messages.return_value = [Plain("原话")]
        event.message_obj = SimpleNamespace(
            raw_message={}, message_id="receive-1", timestamp=1723000000, group=SimpleNamespace(group_name="测试聊天"),
        )

    async def test_session_identity_reload_and_target_lookup(self) -> None:
        manager = self.plugin.chat_manager
        await manager.initialize()
        await self.plugin.on_feature_message(self.event)
        message = self.extras["maibot_session_message"]
        entry = self.plugin._new_entry(self.event)
        self.assertEqual(message.received_at, self.event.created_at)
        self.assertEqual(entry["_session_message"].received_at, self.event.message_obj.timestamp)
        self.assertEqual(manager.get_session_name(message.session_id), "测试聊天")
        renamed = replace(message, message_info=MessageInfo(UserInfo("22", "乙"), GroupInfo("101", "新群名")))
        private = replace(message, session_id="receive:FriendMessage:11", message_info=MessageInfo(UserInfo("11", "甲")))
        first, second, _ = await asyncio.gather(
            manager.get_or_create_session(private), manager.get_or_create_session(private),
            manager.get_or_create_session(renamed),
        )
        self.assertIs(first, second)
        await manager.shutdown()
        self.assertFalse(manager.last_messages)
        restored = ChatManager()
        self.addAsyncCleanup(restored.shutdown)
        await restored.initialize()
        self.assertEqual(restored.get_session_name(private.session_id), "甲的私聊")
        self.assertEqual(restored.get_session_name(message.session_id), "新群名")
        self.assertIsNone(restored.sessions[message.session_id].user_id)
        self.assertEqual(restored.resolve_session_ids_by_target(platform="receive", target_id="101", chat_type="group"),
                         {message.session_id})

    async def test_store_opt_in_dedup_and_reply_scope(self) -> None:
        self.assertFalse(self.plugin.memory_config["memory_store_messages"])
        self.event.unified_msg_origin = "receive:GroupMessage:dedup"
        self.event.message_obj.message_id = "not-stored"
        await self.plugin.on_feature_message(self.event)
        self.plugin.memory_config["memory_store_messages"] = True
        self.event.message_obj.message_id = "received-repeat"
        await self.plugin.on_feature_message(self.event)
        await self.plugin.on_feature_message(self.event)
        message = self.extras["maibot_session_message"]
        with get_db_session(auto_commit=False) as session:
            rows = session.exec(select(Messages).filter_by(session_id=message.session_id)).all()
        self.assertEqual(len(rows), 1)
        restored = SessionMessage.from_db_instance(rows[0])
        self.assertEqual(restored.raw_message.to_dict(), message.raw_message.to_dict())
        self.assertEqual(restored.received_at, self.event.created_at)
        self.assertEqual(restored.timestamp, datetime.fromtimestamp(1723000000))
        other = replace(message, session_id="receive:GroupMessage:102", raw_message=MessageSequence([]).reply(message.message_id))
        await other.process(host=self.plugin)
        self.assertNotIn("原话", other.processed_plain_text)
        same = replace(message, raw_message=MessageSequence([]).reply(message.message_id))
        await same.process(host=self.plugin)
        self.assertIn("甲的消息: 原话", same.processed_plain_text)

    async def test_only_confirmed_reply_ids_are_stored(self) -> None:
        self.plugin.memory_config["memory_store_messages"] = True
        self.event.message_obj.message_id = "incoming-reply-test"
        self.event.unified_msg_origin = "receive:GroupMessage:outgoing"
        await self.plugin.on_feature_message(self.event)
        runtime = self.plugin.runtime_of(self.event.unified_msg_origin)
        self.event.send = AsyncMock(side_effect=[None, {"message_id": "platform-123"}, False])
        for text, expected in (("无回执", True), ("已回执", True), ("失败", False)):
            self.assertEqual(await runtime.send_reply_item(self.event, MessageChain([Plain(text)]), 0), expected)
        with get_db_session(auto_commit=False) as session:
            rows = session.exec(select(Messages).filter_by(session_id=self.event.unified_msg_origin, user_id="99")).all()
        self.assertEqual([(row.message_id, row.processed_plain_text) for row in rows], [("platform-123", "已回执")])
        self.assertIsNone(rows[0].received_at)

    async def test_filtered_user_cannot_write_or_recover_archived_text(self) -> None:
        self.plugin.memory_config.update(memory_store_messages=True)
        await self.plugin.on_feature_message(self.event)
        self.plugin.memory_config.update(memory_filter_enabled=True, memory_filter_chats="user:11")
        self.event.message_obj.message_id = "blocked"
        await self.plugin.on_feature_message(self.event)
        with get_db_session(auto_commit=False) as session:
            self.assertEqual(session.exec(select(Messages.message_id)).all(), ["receive-1"])
        quote = replace(self.extras["maibot_session_message"], raw_message=MessageSequence([]).reply("receive-1"))
        await quote.process(host=self.plugin)
        self.assertNotIn("原话", quote.processed_plain_text)

    async def test_command_notice_and_aborted_hooks(self) -> None:
        seen = []
        for name in ("chat.receive.before_process", "chat.receive.after_process"):
            async def hook(message, stage=name):
                seen.append((stage, message.initialized))
                return not message.initialized

            self.plugin.feature_store.hooks.listeners[name].append(hook)
        await self.plugin.on_feature_message(self.event)
        self.assertEqual(seen, [("chat.receive.before_process", False), ("chat.receive.after_process", True)])
        self.assertTrue(self.extras["maibot_receive_aborted"])
        self.assertFalse(self.plugin.chat_manager.last_messages)
        self.plugin.feature_store.hooks.listeners.clear()
        self.extras.clear()
        self.command.return_value = True
        await self.plugin.on_feature_message(self.event)
        self.assertFalse(self.plugin.chat_manager.last_messages)
        self.event.stop_event.assert_not_called()
        self.command.return_value = False
        self.extras.clear()
        self.event.message_obj.raw_message = {"post_type": "notice"}
        await self.plugin.on_feature_message(self.event)
        self.assertTrue(self.extras["maibot_session_message"].is_notify)
        self.assertTrue(self.plugin._new_entry(self.event)["is_notify"])
        self.assertFalse(self.plugin._expression_buffer)

    async def test_voice_transcription_and_placeholder(self) -> None:
        provider = SimpleNamespace(get_text=AsyncMock(return_value="语音内容"))
        self.plugin.context.get_using_stt_provider_async = AsyncMock(return_value=provider)
        voice = MagicMock(spec=Record)
        voice.convert_to_file_path = AsyncMock(return_value="audio.wav")
        self.event.get_messages.return_value = [Plain("[VOICE]"), voice]
        with patch.object(global_config.voice, "enable_asr", True):
            await self.plugin.on_feature_message(self.event)
        self.assertEqual(self.extras["planner_transcript"], "语音内容")
        self.assertEqual(self.extras["maibot_session_message"].processed_plain_text, "[语音: 语音内容]")
        provider.get_text.assert_awaited_once_with(audio_url="audio.wav")

    async def test_structured_mention_and_forward_reference(self) -> None:
        message = SessionMessage(account_id="99", raw_message=MessageSequence([
            AtComponent("99", "小麦"), TextComponent("/help"),
        ]))
        await message.process()
        self.assertEqual(get_command_text(message), "/help")
        message.account_id = "88"
        self.assertEqual(get_command_text(message), "@小麦 /help")
        message.raw_message = MessageSequence([ForwardNodeComponent([
            ForwardComponent("甲", "a", [TextComponent("节点原话")], user_id="11"),
            ForwardComponent("乙", "b", [ReplyComponent("a")], user_id="22"),
        ])])
        await message.process()
        self.assertIn("回复了甲的消息: 节点原话", message.processed_plain_text)

    async def test_open_session_requires_unambiguous_route(self) -> None:
        manager = self.plugin.chat_manager
        target = {"platform": "receive", "group_id": "101"}
        with self.assertRaisesRegex(ValueError, "真实会话 ID"):
            await manager.open_session(**target)
        first, created = await manager.open_session(**target, account_id="99", session_id="opaque:1")
        self.assertTrue(created)
        self.assertFalse(manager.last_messages)
        second, created = await manager.open_session(**target, account_id="88", session_id="opaque:2")
        self.assertTrue(created)
        self.assertNotEqual(first.session_id, second.session_id)
        with self.assertRaisesRegex(ValueError, "多个聊天流"):
            await manager.open_session(**target)
        with self.assertRaisesRegex(ValueError, "其他目标"):
            await manager.open_session(platform="receive", group_id="202", session_id="opaque:1")
        await manager.shutdown()
        reopened, created = await manager.open_session(**target, account_id="99")
        self.assertFalse(created)
        self.assertEqual(reopened.session_id, first.session_id)

    async def test_receive_waits_for_its_own_migration(self) -> None:
        session_id = self.event.unified_msg_origin
        await chat_migration_gate.pause({session_id})
        task = asyncio.create_task(self.plugin.on_feature_message(self.event))
        try:
            await asyncio.sleep(0)
            self.assertFalse(task.done())
            self.assertNotIn(session_id, self.plugin.chat_manager.last_messages)
            self.command.assert_not_awaited()
        finally:
            chat_migration_gate.resume({session_id})
            await task
        self.assertNotIn(session_id, chat_migration_gate.active)
        self.assertEqual(self.extras["maibot_session_message"].received_at, self.event.created_at)

    async def test_hook_mutation_reaches_planner_but_cannot_change_route(self) -> None:
        hooks = self.plugin.feature_store.hooks
        self.assertTrue(hooks.get_hook_spec("chat.receive.before_process").allow_kwargs_mutation)

        async def rewrite(message):
            message.session_id = "other"
            message.message_info.user_info.user_id = "88"
            message.received_at = 1
            message.raw_message.components[0].text = "改写后"

        async def decorate(message):
            message.processed_plain_text += "正文"

        hooks.listeners["chat.receive.before_process"].append(rewrite)
        hooks.listeners["chat.receive.after_process"].append(decorate)
        await self.plugin.on_feature_message(self.event)
        message = self.extras["maibot_session_message"]
        self.assertEqual((message.session_id, message.sender_id), (self.event.unified_msg_origin, "11"))
        self.assertEqual(message.received_at, self.event.created_at)
        self.assertEqual(message.processed_plain_text, "改写后正文")
        self.assertEqual(self.event.get_messages()[0].text, "原话")
        entry = self.plugin._new_entry(self.event)
        with (
            patch("maibot.astrbot_compat.core.entries.process_image_message", return_value=("原话", [])),
            patch("maibot.astrbot_compat.core.entries._build_blocks", return_value=[]),
            patch("maibot.astrbot_compat.core.entries._reply_sees_images", return_value=False),
            patch("maibot.astrbot_compat.core.entries.is_command_message", return_value=False),
        ):
            await prepare_entry(self.plugin.context, {}, self.event, entry)
        self.assertFalse(entry["_skip"])
        self.assertEqual(entry["text"], "改写后正文")

    def test_command_alias_respects_disabled_sessions_and_regex_priority(self) -> None:
        service = self.plugin.component_query_service
        executor = AsyncMock()
        info = CommandInfo("local", "probe", re.compile(r"^/probe (?P<name>\w+)$"), executor, aliases=("/probe", "探针"))
        service.commands["local.probe"] = info
        self.assertEqual(service.find_command_by_text("/probe 示例")[1], {"name": "示例"})
        self.assertEqual(service.find_command_by_text("探针 示例", "A"), (executor, {}, info))
        info.disabled_sessions.add("A")
        self.assertIsNone(service.find_command_by_text("探针 示例", "A"))
        info.enabled = False
        self.assertIsNone(service.find_command_by_text("/probe 示例", "B"))

    async def test_registered_command_precedes_ban_and_never_enters_memory(self) -> None:
        self.plugin.message_filter = MessageFilter({"features_ban_words": "原话"})
        self.command.return_value = True
        await self.plugin.on_feature_message(self.event)
        self.assertTrue(self.extras["maibot_receive_aborted"])
        self.event.stop_event.assert_not_called()
        self.command.return_value = False
        for config in ({"features_ban_words": "原话"}, {"features_ban_msgs_regex": "^原.+"}):
            self.extras.clear()
            self.event.stop_event.reset_mock()
            self.plugin.message_filter = MessageFilter(config)
            await self.plugin.on_feature_message(self.event)
            self.event.stop_event.assert_called_once()
            self.assertFalse(self.plugin.chat_manager.last_messages)

    async def test_sender_process_quote_typing_and_echo(self) -> None:
        await self.plugin.on_feature_message(self.event)
        self.plugin.memory_config["memory_store_messages"] = True
        sender = self.plugin.runtime_of(self.event.unified_msg_origin).message_sender
        message = sender.prepare_message(self.event, MessageChain([Plain("回答")]))
        self.event.send = AsyncMock(return_value={"data": {"message_id": 42}})
        with (
            patch("maibot.src.chat.message_receive.uni_message_sender.calculate_typing_time", return_value=0.23),
            patch("maibot.src.chat.message_receive.uni_message_sender.asyncio.sleep") as sleep,
        ):
            self.assertTrue(await sender.send_message(
                message, event=self.event, typing=True, delay=2, set_reply=True, reply_message_id="receive-1",
            ))
        sleep.assert_awaited_once_with(0.23)
        chain = self.event.send.await_args.args[0].chain
        self.assertIsInstance(chain[0], Reply)
        self.assertEqual((chain[0].id, chain[1].text), ("receive-1", "回答"))
        self.assertTrue(message.initialized)
        self.assertEqual(message.platform_message_id, "42")
        with self.assertRaisesRegex(ValueError, "再次投递"):
            await sender.send_message(message, event=self.event)
        self.event.send.assert_awaited_once()
        with get_db_session(auto_commit=False) as session:
            row = session.exec(select(Messages).filter_by(message_id="42")).one()
        self.assertEqual((row.reply_to, row.processed_plain_text), ("receive-1", "回答"))
        delayed = sender.prepare_message(self.event, MessageChain([Plain("迟到回执")]))
        for echo in (message.message_id, delayed.message_id):
            await self.plugin.echo_message_process(
                {"content": {"type": "echo", "echo": echo, "actual_id": "late"}},
                message=delayed, event=self.event, storage_message=False,
            )
            self.assertEqual(delayed.platform_message_id, "late" if echo == delayed.message_id else None)
        with get_db_session(auto_commit=False) as session:
            self.assertIsNone(session.exec(select(Messages).filter_by(message_id="late")).first())

    async def test_ambiguous_receipts_do_not_archive_whole_text(self) -> None:
        await self.plugin.on_feature_message(self.event)
        self.plugin.memory_config["memory_store_messages"] = True
        runtime = self.plugin.runtime_of(self.event.unified_msg_origin)

        async def split(chain):
            for index in (1, 2):
                record_send_result(self.event, chain, {"message_id": f"partial-{index}"})

        self.event.send = AsyncMock(side_effect=split)
        self.assertTrue(await runtime.send_reply_item(self.event, MessageChain([Plain("长正文")]), 0))
        with get_db_session(auto_commit=False) as session:
            self.assertFalse(session.exec(select(Messages).filter_by(user_id="99")).all())

    async def test_local_command_permission_hooks_and_handoff(self) -> None:
        executor = AsyncMock(return_value=(True, "完成", 1))
        info = CommandInfo("local", "probe", re.compile(r"^/probe (?P<name>\w+)$"), executor)
        self.plugin.component_query_service.commands["local.probe"] = info
        self.event.is_at_or_wake_command = True
        self.event.get_message_str.return_value = "/probe 示例"
        self.event.get_messages.return_value = [Plain("/probe 示例")]
        self.event.is_admin.return_value = False
        self.plugin.memory_config["memory_store_messages"] = True
        await self.plugin.on_feature_message(self.event)
        executor.assert_not_awaited()
        self.event.stop_event.assert_called_once()
        self.event.is_admin.return_value = True
        hooks = self.plugin.feature_store.hooks.listeners
        before = AsyncMock(return_value={"matched_groups": {"name": "替换"}})
        after = AsyncMock(return_value={"continue_process": True, "intercept_message_level": 0})
        hooks["chat.command.before_execute"].append(before)
        hooks["chat.command.after_execute"].append(after)
        self.extras.clear()
        self.event.stop_event.reset_mock()
        await self.plugin.on_feature_message(self.event)
        self.assertEqual(before.await_args.kwargs["matched_groups"], {"name": "示例"})
        self.assertEqual(executor.await_args.kwargs["matched_groups"], {"name": "替换"})
        self.assertEqual(after.await_args.kwargs["response"], "完成")
        message = self.extras["maibot_session_message"]
        self.assertTrue(message.is_command)
        self.assertEqual(message.message_info.additional_config["intercept_message_level"], 0)
        self.event.stop_event.assert_not_called()
        self.extras.clear()
        before.return_value = False
        await self.plugin.on_feature_message(self.event)
        executor.assert_awaited_once()
        after.assert_awaited_once()
        self.assertTrue(self.extras["maibot_receive_aborted"])
        with get_db_session(auto_commit=False) as session:
            self.assertFalse(session.exec(select(Messages)).all())
        self.extras.clear()
        info.disabled_sessions.add(self.event.unified_msg_origin)
        await self.plugin.on_feature_message(self.event)
        self.assertFalse(self.extras["maibot_session_message"].is_command)
        self.command.return_value = True
        info.disabled_sessions.clear()
        self.extras.clear()
        await self.plugin.on_feature_message(self.event)
        self.assertEqual(before.await_count, 2)
        self.assertTrue(self.extras["maibot_receive_aborted"])
