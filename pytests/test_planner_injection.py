from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, Mock, patch

from maibot.astrbot_compat.adapters.compaction import project_chat_messages
from maibot.astrbot_compat.event.person_view import to_session_message
from maibot.src.A_memorix.core.utils.profile_text import build_structured_profile_text
from maibot.src.chat.message_receive.message import GroupInfo, MessageInfo, SessionMessage, UserInfo
from maibot.src.common.data_models.message_component_data_model import AtComponent, MessageSequence, ReplyComponent
from maibot.src.config.config import global_config
from maibot.src.maisaka.context.message_id_alias import to_display_message_id
from maibot.src.maisaka.jargon_context_matcher import _extract_other_user_texts
from maibot.src.maisaka.memory.image_injector import image_memory_injector
from maibot.src.maisaka.memory.person_profile import build_person_profile_injection_messages
from maibot.src.maisaka.reasoning_engine import Decider


class PlannerInjectionTest(IsolatedAsyncioTestCase):
    async def test_merge_and_target_aware_reuse(self) -> None:
        for config, name in ((global_config.a_memorix.plugin, "enabled"),
                             (global_config.a_memorix.person_profile, "enabled"),
                             (global_config.memory_tuning, "inject_recall"),
                             (global_config.memory_tuning, "heuristic_recall_enabled"),
                             (global_config.memory_tuning, "profile_injection")):
            self.enterContext(patch.object(config, name, True))
        event = Mock(unified_msg_origin="Mock:GroupMessage:1")
        event.get_group_id.return_value = "1"
        event.get_self_id.return_value = "99"
        extras = {}
        event.get_extra.side_effect = extras.get
        event.set_extra.side_effect = extras.__setitem__
        batch = [{"sender_id": mid, "message_id": mid, "sender": mid, "text": mid, "components": [object()], "image_paths": ["0"]}
                 for mid in ("A", "B")]
        host = Mock(image_memory_enabled=True)
        host.memory_scope.allowed.side_effect = lambda chat, user: user != "blocked"
        host.feature_store.list_injectable_jargons.return_value = [{"content": "飞花", "meaning": "测试释义", "count": 1}]
        self.enterContext(patch("maibot.src.maisaka.jargon_context_matcher.load_high_frequency_terms", return_value={}))
        hits = [SimpleNamespace(content="印象")]
        host.heuristic_memory.build_injection_message = AsyncMock(return_value=hits)
        host._recall_for_reply = AsyncMock(return_value=[SimpleNamespace(content="普通召回")])
        profile = self.enterContext(patch("maibot.src.maisaka.reasoning_engine.build_person_profile_injection_messages",
                                          new=AsyncMock(return_value=["画像"])))
        image = self.enterContext(patch("maibot.src.maisaka.memory.image_injector.image_memory_injector.build_injection_message",
                                        new=AsyncMock(return_value="图片")))
        engine = Decider(context=None, plugin=host)
        for reply in (False, True, True):
            result = await engine._build_planner_injected_user_messages(
                event, batch, [{"role": "user", "content": "飞花"}], selected=batch[1] if reply else None, for_reply=reply,
            )
            self.assertEqual("普通召回" in str(result), reply)
            self.assertIn("【启发式记忆-内部参考】", str(result))
            for text in ("测试释义", "印象", "画像", "图片"):
                self.assertIn(text, str(result))
        image.assert_awaited_once_with(session_id=event.unified_msg_origin, source_messages=batch,
                                       search=host.memory_service.image_memory)
        host.heuristic_memory.build_injection_message.assert_awaited_once()
        profile.assert_awaited_once()
        self.assertEqual(profile.await_args.kwargs["anchor_message"].sender_id, "B")
        self.assertIs(profile.await_args.kwargs["pending_messages"], host.heuristic_memory.build_injection_message.await_args.args[1])
        host._recall_for_reply.assert_awaited_once_with(event.unified_msg_origin, "B", hits)
        self.assertEqual(to_session_message(event, batch[1]).sender_id, "B")
        earlier = await engine._build_planner_injected_user_messages(event, batch, [], selected=batch[0], for_reply=True)
        self.assertIn("图片", earlier)
        self.assertEqual(image.await_count, 2)
        self.assertEqual(image.await_args.kwargs["source_messages"], [batch[0]])
        blocked = {**batch[1], "sender_id": "blocked"}
        result = await engine._build_planner_injected_user_messages(event, batch, [], selected=blocked, for_reply=True)
        self.assertNotIn("画像", str(result))
        self.assertNotIn("印象", str(result))

    async def test_profile_injection_filters_targets_and_uses_contextual_candidates(self) -> None:
        anchor = SessionMessage(
            message_id="1", session_id="Mock:GroupMessage:A", bot_user_id="99", processed_plain_text="要去游泳吗",
            message_info=MessageInfo(UserInfo("11", "小明"), GroupInfo("A", "群")),
            raw_message=MessageSequence([AtComponent("99"), AtComponent("22"), ReplyComponent("3", target_message_sender_id="11")]),
        )
        other = SessionMessage(message_id="2", session_id="Mock:GroupMessage:B", processed_plain_text="其他群")
        profile = build_structured_profile_text(
            person_id="11", stable_facts=["喜欢骑行"], recent_interactions=["第一条", "第二条", "第三条"],
            uncertain_notes=["无关未确认信息"],
        )
        service = Mock()
        service.plugin.memory_scope.allowed.side_effect = lambda chat, user: user != "22"
        service.profile_admin = AsyncMock(return_value={
            "success": True, "person_name": "阿明", "profile_text": profile,
            "uncertain_candidates": [{"text": "可能喜欢游泳"}],
        })
        blocks = await build_person_profile_injection_messages(
            anchor_message=anchor, pending_messages=[other, anchor], memory_service=service,
        )
        service.profile_admin.assert_awaited_once_with(
            action="query", person_id='["Mock","11"]', chat_id="Mock:GroupMessage:A", limit=4, context_text="要去游泳吗",
        )
        self.assertEqual(len(blocks), 1)
        for expected in ("阿明：", "喜欢骑行", "第二条", "未确认，不可当作确定事实", "可能喜欢游泳"):
            self.assertIn(expected, blocks[0])
        for excluded in ("第三条", "无关未确认信息", "维护备注", "其他群"):
            self.assertNotIn(excluded, blocks[0])

    async def test_image_injection_bounds_reads_and_deduplicates_exact_matches(self) -> None:
        data = AsyncMock(return_value=b"pixels")
        self.enterContext(patch("maibot.src.maisaka.memory.image_injector.read_image_bytes", data))
        hit = {"match_kind": "exact_hash", "similarity": 1, "observations": [{"text": "这是一张猫图"}]}
        search = AsyncMock(return_value={"success": True, "status": "unavailable", "hits": [hit]})
        result = await image_memory_injector.build_injection_message(
            session_id="chat", search=search,
            source_messages=[
                {"message_id": "old", "components": [SimpleNamespace(type="image")]},
                {"message_id": "1", "components": [SimpleNamespace(type="image") for _ in range(5)]},
                {"message_id": "new", "components": [SimpleNamespace(type="text")]},
            ],
        )
        self.assertEqual(result.count("这是一张猫图"), 1)
        self.assertEqual(data.await_count, 3)
        self.assertEqual(search.await_count, 3)
        for index, call in enumerate(search.await_args_list):
            self.assertEqual(call.kwargs["current_external_ref"], f"chat:chat:1:{index}")
            self.assertEqual(call.kwargs["chat_id"], "chat")
            self.assertEqual(call.kwargs["image_bytes"], b"pixels")

    async def test_image_injection_distinguishes_ingested_and_pending_components(self) -> None:
        data = AsyncMock(return_value=b"original")
        self.enterContext(patch("maibot.src.maisaka.memory.image_injector.read_image_bytes", data))
        search = AsyncMock(return_value={"success": True, "status": "ready", "hits": []})
        pending = SimpleNamespace(type="image")
        message = {
            "message_id": "m", "components": [SimpleNamespace(type="text"), SimpleNamespace(type="image"), pending],
            "image_memory_hashes": {"1": "asset"}, "image_hashes": ["compressed", "compressed2"],
        }
        await image_memory_injector.build_injection_message(session_id="chat", source_messages=[message], search=search)
        data.assert_awaited_once_with(pending)
        first, second = search.await_args_list
        self.assertEqual(first.kwargs["content_hash"], "asset")
        self.assertNotIn("image_bytes", first.kwargs)
        self.assertEqual(first.kwargs["current_external_ref"], "chat:chat:m:1")
        self.assertEqual(second.kwargs["image_bytes"], b"original")
        self.assertNotIn("content_hash", second.kwargs)
        self.assertEqual(second.kwargs["current_external_ref"], "chat:chat:m:2")

    def test_jargon_matches_each_visible_user_message_once(self) -> None:
        message_id = "ROBOT1.0_historical_message"
        short = to_display_message_id(message_id)
        history = [
            {"role": "user", "content": [{"type": "text", "text": text} for text in ("原话", "消息id：" + message_id)]},
            {"role": "user", "content": f'<message msg_id="{short}" user="甲">\n重复的投影'},
            {"role": "user", "content": '<message msg_id="2" user="甲">\n第二条'},
            {"role": "user", "content": '<message msg_id="2" user="甲">\n同一条'},
            {"role": "user", "content": "通知", "is_notify": True},
            {"role": "tool", "content": "工具结果"},
            {"role": "user", "content": "<Quoted Message>\n旧话题\n</Quoted Message>"},
            {"role": "user", "content": "没有编号"},
            {"role": "user", "content": "没有编号"},
        ]
        self.assertEqual(_extract_other_user_texts(project_chat_messages(history, "A")), ["原话", "第二条", "没有编号", "没有编号"])

    def test_reference_excludes_own_message_and_sender_metadata(self) -> None:
        history = [
            {"role": "user", "content": '<message user="麦" is_self_message="true">自己'},
            {"role": "user", "content": [{"type": "text", "text": t}
                                         for t in ("飞花", "<system_reminder>昵称", "消息id：1")]},
        ]
        messages = project_chat_messages(history, "A")
        self.assertEqual(_extract_other_user_texts(messages), ["飞花"])
        user = messages[-1]
        user.raw_message.components.append(ReplyComponent(target_message_id="2"))
        user.raw_message.text("继续  聊")
        self.assertEqual(_extract_other_user_texts(messages), ["飞花 继续 聊"])
        user.original_message.is_bot = True
        self.assertEqual(_extract_other_user_texts(messages), [])
