"""入站处理、聊天流恢复、引用回查与命令边界。"""

from astrbot.api.event import MessageChain
from astrbot.api.message_components import Plain, Record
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
from maibot.src.config.config import global_config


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
        event.get_extra.side_effect = self.extras.get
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
        self.event.get_extra.side_effect = lambda key=None, default=None: (
            self.extras.get(key, default) if key else self.extras
        )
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
