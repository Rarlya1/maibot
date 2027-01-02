from astrbot.api.message_components import Image, Reply
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, Mock, patch
import hashlib
import json

from maibot.astrbot_compat.adapters.compaction import project_chat_messages, project_messages
from maibot.astrbot_compat.core.entries import entry_blocks
from maibot.astrbot_compat.core.handover import Handover
from maibot.astrbot_compat.core.planner_tools import PlannerTurn
from maibot.astrbot_compat.event.person_view import to_session_message
from maibot.astrbot_compat.utils.persist import _anchor_of
from maibot.src.config.config import global_config
from maibot.src.core.tooling import ToolInvocation
from maibot.src.llm_models.payload_content.context_item import (
    AssistantMessageItem, ContextImagePart, ContextItemMeta, ContextTextPart, ProviderReplayFragment, ProviderScope,
)
from maibot.src.maisaka.chat_loop_service import MaisakaChatLoopService, build_decision_context
from maibot.src.maisaka.context.compaction import ContextSummaryMessage
from maibot.src.maisaka.context.history import normalize_tool_call_result_pairs
from maibot.src.maisaka.context.image_attachment import resolve_context_image
from maibot.src.maisaka.context.message_id_alias import to_display_message_id
from maibot.src.maisaka.context.messages import ReferenceMessage, ReferenceMessageType, build_context_items_from_history_entry
from maibot.src.maisaka.context.planner_messages import build_planner_user_prefix_from_session_message
from maibot.src.maisaka.jargon_context_matcher import _extract_other_user_texts
from maibot.src.maisaka.reply_supplement import ReplySupplementPlan, SupplementResources, resolve_supplement
from maibot.src.maisaka.visual.chat_history_refresher import refresh_chat_history_visual_placeholders
from maibot.src.maisaka.visual.message_limiter import limit_latest_images_in_messages


class HistoryTargetTest(IsolatedAsyncioTestCase):
    def test_image_limit_preserves_selected_items_and_clears_stale_replay(self) -> None:
        scope = ProviderScope(1, "mock", "test", "local", "planner")
        image = ContextImagePart("png", "QUJD")
        pinned = AssistantMessageItem(meta=ContextItemMeta.create(item_id="fixed"), parts=(image,))
        history = AssistantMessageItem(
            meta=ContextItemMeta.create(), parts=(image, ContextTextPart("中间"), image),
            replay=ProviderReplayFragment.from_payload(scope, {"images": 2}),
        )
        first, last = limit_latest_images_in_messages([pinned, history], max_image_num=1, preserved_item_ids={"fixed"})
        self.assertIs(first, pinned)
        self.assertEqual(last.parts, (ContextTextPart("[图片]"), ContextTextPart("中间"), image))
        self.assertIsNone(last.replay)
        self.assertIsNotNone(history.replay)

    def test_image_limit_handles_host_blocks_without_truncating_text_or_receipts(self) -> None:
        old = "<image_content>旧图\n说明</image_content>"
        new = "<image_content>新图</image_content>"
        history = [
            {"role": "user", "content": "[图片]" + old + "接着说"},
            {"role": "tool", "content": old, "tool_call_id": "t"},
            {"role": "user", "content": [
                {"type": "text", "text": "[图片][图片]" + old + new},
                {"type": "text", "text": "<Quoted Message>\n[图片]" + new + "\n消息id：1\n</Quoted Message>"},
                {"type": "text", "text": "<system_reminder>昵称"},
            ]},
            {"role": "assistant", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,QUJD"}}]},
        ]
        original = deepcopy(history)
        limited = limit_latest_images_in_messages(history, max_image_num=3)
        self.assertEqual(limited[0]["content"], "[图片]接着说")
        self.assertIs(limited[1], history[1])
        self.assertEqual(limited[2]["content"][0]["text"], "[图片][图片]" + new)
        self.assertEqual(limited[2]["content"][1:], history[2]["content"][1:])
        self.assertIs(limited[3], history[3])
        empty = limit_latest_images_in_messages(history, max_image_num=0)
        self.assertNotIn("<image_content>", str(empty[2]))
        self.assertIn("消息id：1", str(empty[2]))
        self.assertEqual(empty[3]["content"], [{"type": "text", "text": "[图片]"}])
        self.assertEqual(history, original)

    def test_image_refresh_counts_only_bound_body_images_and_fills_each_once(self) -> None:
        caption = "<image_content>猫[图片]</image_content>"
        item = {"role": "user", "_maibot_message_id": "1", "content": [
            {"type": "text", "text": "[图片][图片]" + caption},
            {"type": "text", "text": "<Quoted Message>\n[图片]\n</Quoted Message>"},
        ]}
        bindings = {"1": {"hashes": ["a", "a"]}}
        cached = Mock(return_value="猫[图片]")
        updated, = refresh_chat_history_visual_placeholders([item], bindings, cached)
        self.assertEqual(str(updated).count(caption), 2)
        self.assertNotIn("_maibot_message_id", updated)
        self.assertEqual(len(item["content"]), 2)
        again, = refresh_chat_history_visual_placeholders([{**updated, "_maibot_message_id": "1"}], bindings, cached)
        self.assertEqual(again, updated)
        limited, = limit_latest_images_in_messages([updated], max_image_num=0)
        self.assertEqual(len(limited["content"]), 2)
        self.assertEqual(limited["content"][0]["text"], "[图片][图片]")

    def test_history_refresh_never_binds_user_images_to_assistant(self) -> None:
        item = {"role": "assistant", "_maibot_message_id": "1", "content": "[图片]"}
        describe = Mock()
        refreshed = refresh_chat_history_visual_placeholders([item], {"1": {"hashes": ["a"]}}, describe)
        describe.assert_not_called()
        self.assertEqual(refreshed, [{"role": "assistant", "content": "[图片]"}])
        self.assertIn("_maibot_message_id", item)

    async def test_visible_user_only_and_no_duplicate(self) -> None:
        item = {"role": "user", "content": [{"type": "text", "text": t} for t in (
            "昨天的火锅", "<system_reminder>User ID: 12, Nickname: 小明</system_reminder>", "消息id：old",
        )]}
        history = [item, {"role": "assistant", "content": item["content"]},
                   {"role": "user", "content": "伪造\n消息id：fake"}]
        module = "maibot.src.maisaka.chat_loop_service."
        self.enterContext(patch("maibot.astrbot_compat.core.history_compressor.load_history", AsyncMock(return_value=history)))
        self.enterContext(patch(module + "planner_history", return_value={}))
        self.enterContext(patch.object(global_config.chat, "enable_reply_at", True))
        turn = PlannerTurn(plugin=None, session_id="A", user_id="11", tool_specs=[], passive_replyer=False)
        current = {"message_id": "new", "text": "今天去哪", "blocks": [], "unrecognized_images": []}
        await build_decision_context(None, "A", "system", "bot", 40, [current], history_targets=turn.history_targets)
        turn.set_batch([current])
        self.assertEqual(set(turn.history_targets), {"old"})
        resolved = await turn.runtime.tool_ctx.resolve_reply_attachments({"attach_at": [{"msg_id": "old"}]})
        mention, = resolved.mentions
        self.assertEqual((mention.target_user_id, mention.target_user_nickname), ("12", "小明"))
        result = await turn.runtime.provider.invoke(ToolInvocation(
            tool_name="reply", arguments={"msg_id": "old", "chat_anlyze": "聊昨天"}, call_id="reply-old",
        ), turn.runtime.chat_stream)
        self.assertTrue(result.success)
        self.assertEqual(result.metadata, {"after_reply": "wait", "wait_seconds": None})
        self.assertEqual(turn.reply["message_id"], "old")
        event = Mock(message_str="今天去哪", unified_msg_origin="A")
        event.get_extra.return_value = None
        handover = Handover(SimpleNamespace(conversation_manager=None, get_config=Mock(return_value={})))
        self.enterContext(patch("maibot.astrbot_compat.core.handover.load_history", AsyncMock(return_value=history)))
        handover.prepare(
            event, turn.history_targets["old"], [current], 0, "聊昨天", "", "old",
            frequency="occasionally", quote_context=None,
        )
        req = SimpleNamespace(contexts=[item], extra_user_content_parts=[])
        await handover.inject(event, req, handover.state_of(event))
        self.assertEqual(req.contexts, [item])
        self.assertIn("昨天的火锅", str(req.extra_user_content_parts))
        self.assertTrue(req.extra_user_content_parts[-1]["_no_save"])
        history.clear()
        await build_decision_context(None, "A", "system", "bot", 40, [current], history_targets=turn.history_targets)
        turn.set_batch([current])
        self.assertNotIn("old", turn.batch_message_ids)

    async def test_historical_image_requires_correct_bytes(self) -> None:
        path = Path(self.enterContext(TemporaryDirectory())) / "image"
        path.write_bytes(b"image")
        turn = PlannerTurn(plugin=None, session_id="A", user_id="11", tool_specs=[], passive_replyer=False)
        turn.history_targets["old"] = {"message_id": "old", "image_hashes": ["", hashlib.sha256(b"image").hexdigest()]}
        turn.set_batch([])
        self.enterContext(patch("maibot.src.chat.image_system.image_manager.ImageManager._get_image_record",
                                return_value=SimpleNamespace(full_path=path)))
        with self.assertRaisesRegex(ValueError, "不可读取"):
            await resolve_context_image(turn, "old", 0)
        self.assertEqual(await resolve_context_image(turn, "old", 1), str(path))
        path.write_bytes(b"wrong")
        with self.assertRaisesRegex(ValueError, "不匹配"):
            await resolve_context_image(turn, "old", 1)
        path.unlink()
        with self.assertRaisesRegex(ValueError, "过期"):
            await resolve_context_image(turn, "old", 1)

    def test_planner_prefix_escapes_identity_and_deduplicates_quotes(self) -> None:
        event = Mock(unified_msg_origin="A")
        mid, target = "ROBOT1.0_current_message", "ROBOT1.0_quoted_message"
        event.message_obj.message_id = mid
        event.message_obj.raw_message = {"sender": {"card": "<甲>"}}
        event.get_sender_name.return_value = '小"明&乙'
        event.get_group_id.return_value = "123"
        event.message_obj.group.group_name = "群&聊"
        event.get_messages.return_value = [Reply(id=target), Reply(id=target), Reply(id="7")]
        message = to_session_message(event)
        message.received_at = datetime(2026, 1, 2, 3, 4, 5).timestamp()
        prefix = build_planner_user_prefix_from_session_message(message, include_chat_id=True)
        self.assertEqual(prefix, (
            f'<message msg_id="{to_display_message_id(mid)}" session_id="A" chat_name="群&amp;聊" '
            f'quote="{to_display_message_id(target)},7" time="03:04:05" user="小&quot;明&amp;乙" '
            'group_card="&lt;甲&gt;">\n'
        ))
        message.is_notify = True
        self.assertNotIn("msg_id=", build_planner_user_prefix_from_session_message(message))

    async def test_short_ids_are_planner_only_and_reset_with_visible_history(self) -> None:
        old, new = "ROBOT1.0_historical_message", "ROBOT1.0_pending_message"
        alias, current = to_display_message_id(old), to_display_message_id(new)
        quote = f"<Quoted Message>\n旧话题\n\n消息id：{old}\n</Quoted Message>"
        history = [{"role": "user", "content": [{"type": "text", "text": text} for text in (
            "飞花", "<system_reminder>User ID: 12, Nickname: 小明</system_reminder>", "消息id：" + old,
        )]}, {"role": "assistant", "content": [{"type": "text", "text": text} for text in ("昨日", quote)]}]
        blocks = [{"type": "text", "text": text} for text in ("继续聊", quote, "消息id：" + new)]
        item = {"message_id": new, "blocks": blocks, "sender": "甲", "components": [Image(file="a.png")]}
        self.enterContext(patch("maibot.astrbot_compat.core.history_compressor.load_history", return_value=history))
        self.enterContext(patch("maibot.src.maisaka.chat_loop_service.planner_history", return_value={}))
        self.enterContext(patch.object(global_config.chat, "enable_reply_at", True))
        turn = PlannerTurn(plugin=None, session_id="A", user_id="11", tool_specs=[{"name": "reply"}], passive_replyer=False)
        messages, _, _ = await build_decision_context(None, "A", "系统", "麦", 40, [item], history_targets=turn.history_targets)
        self.assertNotIn("ROBOT1.0", str(messages))
        self.assertEqual(messages[-1]["content"], entry_blocks(item))
        self.assertIn(f'msg_id="{alias}" user="小明"', str(messages))
        self.assertIn(f'quote="{alias}" user="麦" is_self_message="true"', str(messages))
        self.assertEqual(_extract_other_user_texts(project_chat_messages(messages, "A")), ["飞花", "继续聊"])
        self.assertEqual(_anchor_of(history[0]), old)
        self.assertEqual(_anchor_of(history[1]), "")
        self.assertEqual(blocks[1]["text"], quote)
        self.assertEqual(blocks[-1]["text"], "消息id：" + new)
        turn.set_batch([item])
        args = {"msg_id": alias, "chat_anlyze": alias, "attach_at": [alias], "attach_pic": [{"msg_id": current, "index": 0}]}
        await turn.runtime.execute("reply", {"arguments": json.dumps(args)})
        self.assertEqual(turn.reply["message_id"], old)
        self.assertEqual(turn.reply["reference"], alias)
        self.assertEqual(turn.reply["mentions"], (("12", "小明"),))
        self.assertEqual(turn.reply["pic_refs"], ("a.png",))
        turn.history_targets.clear()
        turn.set_batch([item])
        self.assertNotIn(alias, turn.message_id_aliases)
        self.assertFalse((await turn.runtime.execute("reply", args))["success"])

    async def test_supplement_expands_only_visible_unambiguous_references(self) -> None:
        mid = "ROBOT1.0_message_abcdefg"
        alias = to_display_message_id(mid)
        turn = PlannerTurn(plugin=None, session_id="A", user_id="11", tool_specs=[], passive_replyer=True)
        self.enterContext(patch.object(global_config.chat, "enable_reply_at", True))
        turn.set_batch([{"message_id": mid, "components": [Image(file="first")], "sender_id": "42", "sender": "甲"}])
        turn.tool_media["tool_result:photo:0"] = "second"
        resources = SupplementResources.capture(turn)
        inventory = resources.inventory()
        self.assertEqual(inventory["message_ids"], [alias])
        self.assertEqual([it["source"] for it in inventory["pictures"]], [alias, "tool_result:photo:0"])
        plan = ReplySupplementPlan.model_validate({"msg_id": alias, "parts": [
            {"type": "at", "msg_id": alias}, {"type": "reply"}, {"type": "pic", "source": alias, "index": 0},
            {"type": "pic", "source": "tool_result:photo:0", "index": 0},
        ]})
        turn.set_batch([{"message_id": mid, "components": [Image(file="replacement")], "sender_id": "99"}])
        turn.tool_media.clear()
        result = await resolve_supplement(plan, resources, turn)
        self.assertEqual(result.plan.msg_id, mid)
        self.assertEqual(result.mentions, [("42", "甲")])
        self.assertEqual(result.media, [("first", None), ("second", None)])
        with self.assertRaisesRegex(ValueError, "歧义"):
            resources.resolve_id(alias, [alias, mid])

    def test_window_reorders_parallel_results_and_never_reuses_a_later_receipt(self) -> None:
        calls = [{"id": key, "function": {"name": key, "arguments": "{}"}} for key in ("a", "b", "c")]
        rows = [
            *({"role": "user", "content": str(i)} for i in range(7)),
            {"role": "assistant", "tool_calls": calls[:2]},
            {"role": "user", "content": "插入的消息"},
            {"role": "tool", "tool_call_id": "b", "content": "B"},
            {"role": "tool", "tool_call_id": "a", "content": "A"},
            {"role": "assistant", "tool_calls": calls[2:]},
            {"role": "tool", "tool_call_id": "c", "content": "C"},
        ]
        projected = project_messages(rows, "A", for_selection=True)
        selected, reason = MaisakaChatLoopService.select_llm_context_messages(
            [part for row in rows for part in projected[id(row)]], max_context_size=2,
        )
        self.assertEqual(selected[0].processed_plain_text, "3")
        self.assertEqual([m.processed_plain_text for m in selected[-5:]], ["A", "B", "插入的消息", "", "C"])
        self.assertIn("聊天消息 5 条|tool 3 条", reason)

    async def test_planner_replays_only_complete_host_turns_and_original_parallel_calls(self) -> None:
        history = [{"role": "user", "content": f"提问\n消息id：{i}"} for i in range(3)]
        self.enterContext(patch("maibot.astrbot_compat.core.history_compressor.load_history", return_value=history))
        self.enterContext(patch("maibot.src.maisaka.chat_loop_service.planner_history", return_value={}))
        calls = [{"id": key, "function": {"name": key, "arguments": "{}"}} for key in ("a", "b", "c")]
        tools = {
            "0": [{"role": "assistant", "tool_calls": calls[:1]},
                  {"role": "tool", "tool_call_id": "a", "content": "同轮较早的回执"},
                  {"role": "assistant", "tool_calls": calls[1:]},
                  {"role": "tool", "tool_call_id": "b", "content": "不完整的并行结果"}],
            "1": [{"role": "assistant", "tool_calls": calls[1:]},
                  {"role": "tool", "tool_call_id": "c", "content": "C"},
                  {"role": "tool", "tool_call_id": "b", "content": "B"}],
            "2": [{"role": "assistant", "tool_calls": calls[:1]},
                  {"role": "tool", "tool_call_id": "a", "content": "重复"},
                  {"role": "tool", "tool_call_id": "a", "content": "重复"}],
        }
        original = deepcopy(tools)
        turn = PlannerTurn(plugin=None, session_id="A", user_id="11", tool_specs=[], passive_replyer=False)
        messages, _, _ = await build_decision_context(
            None, "A", "系统", "bot", 0, [], tool_history=tools, turn=turn,
        )
        self.assertEqual([m["tool_calls"] for m in messages if m.get("tool_calls")], [calls[1:]])
        self.assertEqual([(m["tool_call_id"], m["content"]) for m in messages if m["role"] == "tool"],
                         [("b", "B"), ("c", "C")])
        self.assertEqual(turn.selected_history_indices, {0, 1, 2})
        self.assertEqual(tools, original)

    def test_window_restores_tool_anchor_reference_and_interleaved_result(self) -> None:
        rows = [
            {"role": "user", "content": "提问\n消息id：1"},
            {"role": "assistant", "tool_calls": [{"id": "c", "function": {"name": "query", "arguments": "{}"}}]},
            {"role": "user", "content": "插入消息"},
            {"role": "tool", "tool_call_id": "c", "content": "查询结果"},
            *({"role": "user", "content": str(i)} for i in range(4)),
        ]
        projected = project_messages(rows, "A")
        question, call, inserted, result, *tail = [part for parts in projected.values() for part in parts]
        summary = ContextSummaryMessage(content="摘要", timestamp=None)
        restore = ReferenceMessage(content="恢复", timestamp=None, reference_type=ReferenceMessageType.CONTEXT_RESTORE)
        history = [summary, restore, question, call, inserted, result, *tail]
        selected, reason = MaisakaChatLoopService.select_llm_context_messages(history, max_context_size=2)
        self.assertEqual(selected, [summary, restore, question, call, result, inserted, *tail])
        self.assertIn("tool_turn_overflow +1", reason)
        expression, _ = MaisakaChatLoopService.select_llm_context_messages(history, request_kind="expression_selector")
        self.assertEqual(expression, [question])
        with self.assertRaisesRegex(ValueError, "缺少前置.*call_id=c"):
            MaisakaChatLoopService._validate_function_call_context_anchors(list(build_context_items_from_history_entry(call)))

    def test_incomplete_parallel_turn_is_not_replayed_as_a_complete_turn(self) -> None:
        rows = [
            {"role": "user", "content": "请求"},
            {"role": "assistant", "tool_calls": [
                {"id": name, "function": {"name": name, "arguments": "{}"}} for name in ("a", "b")
            ]},
            {"role": "tool", "tool_call_id": "a", "content": "结果"},
        ]
        history = [part for parts in project_messages(rows, "A").values() for part in parts]
        selected, counts = normalize_tool_call_result_pairs(history)
        self.assertEqual(selected, history[:1])
        self.assertEqual(counts["unanswered_tool_calls"], 1)
        pending, _ = normalize_tool_call_result_pairs(history, pending_call_ids={"b"})
        self.assertEqual(pending, history)
