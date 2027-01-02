"""真实入站消息按平台用户登记人物主档，按群保存名片。"""

from astrbot.api.message_components import Forward, Plain, Reply
from astrbot.api.star import StarTools
from dataclasses import replace
from sqlmodel import select
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, MagicMock, patch

from maibot.main import MaiBot
from maibot.src.A_memorix.core.utils.person_profile_service import PersonProfileService
from maibot.src.A_memorix.core.utils.summary_identity import SummaryIdentityContext
from maibot.src.chat.message_receive.message import MessageSequence
from maibot.src.common.database.database import get_db_session
from maibot.src.common.database.database_model import PersonInfo
from maibot.src.person_info.person_info import Person, get_person_id


GROUP = "Mock:GroupMessage:person-info-A"
PRIVATE = "Mock:FriendMessage:person-info-B"


class PersonInfoTest(IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        directory = self.enterContext(TemporaryDirectory())
        self.enterContext(patch.object(StarTools, "get_data_dir", return_value=directory))
        self.enterContext(patch("maibot.src.chat.message_receive.bot.is_command_message", new=AsyncMock(return_value=False)))
        context = MagicMock()
        context.get_all_embedding_providers.return_value = []
        self.plugin = MaiBot(context, {"webui_config": {"memory_profile_enabled": True}})
        self.addAsyncCleanup(self.plugin.terminate)
        await self.plugin.on_astrbot_loaded()
        self.service = self.plugin.memory_service
        self.event = MagicMock(unified_msg_origin=GROUP)
        self.event.get_self_id.return_value = "99"
        self.event.get_group_id.return_value = "person-info-A"
        self.event.get_platform_name.return_value = "Mock"
        self.event.get_sender_name.return_value = "群内称呼"
        self.event.get_message_str.return_value = "我们下周去杭州游泳"
        self.event.get_messages.return_value = [Plain("我们下周去杭州游泳")]
        self.event.message_obj.raw_message = {"sender": {"nickname": "原始昵称", "card": "群内称呼"}}

    async def test_real_sender_card_and_profile_aliases(self) -> None:
        for uid in ("101", "102"):
            self.event.get_sender_id.return_value = uid
            self.event.message_obj.message_id = uid
            await self.plugin.on_feature_message(self.event)
        self.assertIsNone(await self.service.resolve_chat_identity(GROUP, "群内称呼"))
        self.assertIsNone(await self.service.resolve_chat_identity("Other:FriendMessage:101", "101"))
        identity = await self.service.resolve_chat_identity(GROUP, "101", user_id_only=True)
        self.assertIn("原始昵称", identity["aliases"])
        self.assertIn("群内称呼", identity["aliases"])
        self.assertEqual(identity, await self.service.resolve_chat_identity(PRIVATE, "101"))
        self.assertEqual(identity["platform"], "Mock")
        Person.register_person(PRIVATE, "101", "私人昵称")
        Person.register_person("Mock:GroupMessage:C", "101", "其他昵称", "C", "其他群名片")
        Person.register_person(GROUP, "101", "新昵称", "person-info-A", "新群名片")
        async with self.service.use_kernel() as kernel:
            profile = PersonProfileService(metadata_store=kernel.metadata_store)
            aliases, _, _ = profile.get_person_aliases(identity["person_id"])
            self.assertIn("新群名片", aliases)
            self.assertIn("新昵称", aliases)
            self.assertNotIn("私人昵称", aliases)
            private, _, _ = profile.get_person_aliases(get_person_id(PRIVATE, "101"))
            self.assertEqual(aliases, private)
            self.assertIn("其他群名片", private)
            self.assertEqual(get_person_id(GROUP, "101"), get_person_id("Mock", "101"))
        person = Person.register_person(GROUP, "101", "新昵称", "person-info-A", "")
        self.assertNotIn("新群名片", person.group_cardname)
        self.assertIn("其他群名片", person.group_cardname)

    async def test_summary_archive_requires_same_platform_and_session_and_opt_in(self) -> None:
        self.event.get_platform_name.return_value = "adapter"
        self.event.get_sender_id.return_value = "801"
        self.event.message_obj.message_id = "reply"
        self.event.get_messages.return_value = [Plain("新消息正文")]
        await self.plugin.on_feature_message(self.event)
        window = self.plugin.memory_flow._pending_window(GROUP, 10)
        reply = window[0]
        self.assertEqual((reply.platform, reply.session_id), ("adapter", GROUP))
        reply.raw_message = MessageSequence([]).reply("archived")
        original = replace(reply, message_id="archived", raw_message=MessageSequence([]), processed_plain_text="历史原话")
        original.message_info = replace(reply.message_info, user_info=replace(
            reply.message_info.user_info, user_id="802", user_nickname="历史称呼",
        ))
        original.store_message_to_db()
        earlier = replace(original, message_id="older")
        earlier.message_info = replace(original.message_info, user_info=replace(
            original.message_info.user_info, user_nickname="旧昵称",
        ))
        earlier.store_message_to_db()
        replace(original, session_id=PRIVATE, processed_plain_text="其他会话").store_message_to_db()
        replace(original, platform="other", processed_plain_text="其他平台").store_message_to_db()
        Person.register_person(GROUP, "802", "主档昵称", "person-info-A", "本群名片")
        Person.register_person(GROUP, "802", "主档昵称", "other", "别群名片")
        async with self.service.use_kernel() as kernel:
            store = kernel.metadata_store
            for enabled, filtered in ((False, False), (True, True), (True, False)):
                self.plugin.memory_config.update(memory_store_messages=enabled, memory_filter_enabled=filtered)
                history, _ = SummaryIdentityContext(store, window).render()
                self.assertEqual("历史原话" in history, enabled and not filtered)
                self.assertNotIn("其他会话", history)
                self.assertNotIn("其他平台", history)
            identity = store.get_person_identity(get_person_id(GROUP, "802"))
            self.assertIn("主档昵称", identity["aliases"])
            self.assertIn("本群名片", identity["aliases"])
            self.assertNotIn("别群名片", identity["aliases"])
            self.assertIn("历史称呼", identity["aliases"])
            self.assertIn("旧昵称", identity["aliases"])

    async def test_filtered_sender_not_registered(self) -> None:
        self.event.get_sender_id.return_value = "filtered"
        self.event.message_obj.message_id = "excluded"
        self.plugin.memory_config.update(memory_filter_enabled=True, memory_filter_chats="user:filtered")
        await self.plugin.on_feature_message(self.event)
        with get_db_session(auto_commit=False) as session:
            record = session.exec(select(PersonInfo).where(PersonInfo.person_id == get_person_id(GROUP, "filtered"))).first()
        self.assertIsNone(record)

    async def test_forward_fetch_and_reply_chain_survive_pending_window(self) -> None:
        self.event.get_sender_id.return_value = "103"
        self.event.message_obj.message_id = "source"
        self.event.message_obj.timestamp = 1000
        self.event.get_messages.return_value = [
            Reply(id="quoted", sender_id="104", sender_nickname="乙", chain=[Plain("被引用正文")]),
            Plain("作者原话"), Forward(id="forward-1"),
        ]
        extras = {}
        self.event.get_extra.side_effect = extras.get
        self.event.set_extra.side_effect = extras.__setitem__
        self.plugin.memory_config.update(memory_filter_enabled=True, memory_filter_chats="user:106")
        fetched = {"messages": [
            {"sender": {"user_id": "105", "card": "丙"}, "message": "远端正文"},
            {"sender": {"user_id": "106", "card": "丁"}, "message": "过滤的内容"},
        ]}
        with patch("maibot.astrbot_compat.utils.forward.OneBotClient.get_forward_msg", return_value=fetched):
            await self.plugin.on_feature_message(self.event)
        messages = self.plugin.memory_flow._pending_window(GROUP, 10)
        self.assertEqual(messages[0].processed_plain_text, "作者原话")
        async with self.service.use_kernel() as kernel:
            history, catalog = SummaryIdentityContext(kernel.metadata_store, messages).render()
        self.assertIn("被引用正文", history)
        self.assertIn("远端正文", history)
        self.assertIn("非当前作者自述", history)
        self.assertIn("丙", catalog)
        self.assertNotIn("过滤的内容", history)
        self.assertNotIn("丁", catalog)
