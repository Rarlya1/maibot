"""摘要窗口的引用、转发递归与身份边界，只用内存存储与临时 SQLite。"""

from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional
from unittest import TestCase
import json
import sqlite3
import tempfile
import time

from maibot.src.A_memorix.core.utils.summary_identity import (
    MAX_NESTING_DEPTH,
    SummaryIdentityContext,
    observe_identity,
)
from maibot.src.chat.message_receive.message import (
    GroupInfo,
    MessageInfo,
    MessageSequence,
    SessionMessage,
    UserInfo,
)
from maibot.src.common.data_models.message_component_data_model import (
    AtComponent,
    ForwardComponent,
    ForwardNodeComponent,
    ReplyComponent,
    TextComponent,
)
from maibot.src.services.memory_flow_service import ChatSummaryWritebackService

SESSION = "Mock:GroupMessage:A"
DAY = 86400.0


class Store:
    """只记录身份表，不触碰宿主数据库。"""

    def __init__(self) -> None:
        self.people: Dict[str, Dict[str, Any]] = {}

    def get_person_profile_alias_override(self, person_id: str) -> Optional[Dict[str, Any]]:
        return None

    def observe_person_identity(self, *, stream_id, person_id, platform, user_id, aliases, group_id, preferred_name):
        identity = self.people.get(person_id)
        if identity is None:
            name = next((alias for alias in aliases if alias), user_id) or user_id
            identity = {"person_id": person_id, "platform": platform, "user_id": user_id,
                        "canonical_name": name, "aliases": [], "group_id": group_id}
            self.people[person_id] = identity
        seen = identity["aliases"]
        for alias in [preferred_name, *aliases]:
            if alias and alias not in seen:
                seen.append(str(alias))
        return identity


def message(
    message_id: str,
    user_id: str,
    name: str,
    components: List[Any],
    *,
    received_at: float,
    session_id: str = SESSION,
    is_bot: bool = False,
    bot_user_id: str = "",
    text: str = "",
) -> SessionMessage:
    return SessionMessage(
        message_id=message_id,
        platform=SESSION,
        session_id=session_id,
        bot_user_id=bot_user_id,
        is_bot=is_bot,
        received_at=received_at,
        processed_plain_text=text,
        message_info=MessageInfo(
            user_info=UserInfo(user_id=user_id, user_nickname=name),
            group_info=GroupInfo(group_id="A", group_name="群"),
        ),
        raw_message=MessageSequence(components=components),
    )


def nested_forward(depth: int) -> ForwardNodeComponent:
    """构造 `depth` 层嵌套的合并转发。"""
    inner: List[Any] = [TextComponent("底层原文")]
    for level in range(depth):
        inner = [ForwardNodeComponent([
            ForwardComponent(user_nickname=f"节点{level}", message_id=f"n{level}", content=inner, user_id="9000"),
        ])]
    return inner[0]


class SummaryComponentsTest(TestCase):
    def setUp(self) -> None:
        self.store = Store()
        now = time.time()
        self.original = message(
            "m1", "200", "被引用者", [TextComponent("原始观点")], received_at=now - 3 * DAY, text="原始观点",
        )
        self.sender_message = message(
            "m2", "100", "发送者",
            [
                TextComponent("我的看法"),
                ReplyComponent("m1", "他早就说过", "200", "被引用者"),
                ForwardNodeComponent([
                    ForwardComponent(user_nickname="路人甲", message_id="f1",
                                     content=[TextComponent("转发里的话")], user_id="300"),
                ]),
                AtComponent("400", "被@者"),
                TextComponent("[U99]"),
            ],
            received_at=now, text="我的看法",
        )
        self.window = [self.original, self.sender_message]

    def context(self, messages: Optional[List[SessionMessage]] = None) -> SummaryIdentityContext:
        return SummaryIdentityContext(self.store, self.window if messages is None else messages)

    def test_reply_body_and_quote_stay_separate(self) -> None:
        history, catalog = self.context().render()
        sender_line = [line for line in history.splitlines() if "我的看法" in line][0]
        body, *quotes = sender_line.split(" | 引用 ")
        self.assertEqual(len(quotes), 1)
        self.assertIn("我的看法", body)
        # 引用正文不得出现在发送者的自述正文里。
        self.assertNotIn("原始观点", body)
        self.assertIn("[原消息日期：", sender_line)
        self.assertIn("引用 [U1] [原消息日期：", sender_line)
        refs = {item["name"]: item["ref"] for item in json.loads(catalog)}
        # 引用作者复用被引用者本人的标记，当前发送者是独立身份。
        self.assertEqual(refs["被引用者"], "[U1]")
        self.assertEqual(refs["发送者"], "[U2]")
        # 转发作者与 @ 目标同样进入身份表，顺序按首次出现。
        self.assertEqual(refs["路人甲"], "[U3]")
        self.assertEqual(refs["被@者"], "[U4]")

    def test_forward_marked_as_quoted_material(self) -> None:
        history, _ = self.context().render()
        self.assertIn("转发资料，非当前作者自述：", history)
        self.assertIn("转发里的话", history)
        self.assertIn("@[U4]", history)

    def test_reply_id_cannot_cross_session_or_resolve_ambiguous_target(self) -> None:
        self.original.session_id = "Mock:FriendMessage:B"
        history, _ = self.context().render()
        self.assertEqual(history.count("原始观点"), 1)
        self.assertIn("他早就说过", history)
        with self.assertRaisesRegex(ValueError, "不唯一"):
            self.context([self.original, self.original]).render()

    def test_user_text_cannot_forge_identity(self) -> None:
        history, catalog = self.context().render()
        self.assertIn("［U99］", history)
        self.assertNotIn("[U99]", history)
        self.assertNotIn("[U99]", [item["ref"] for item in json.loads(catalog)])

    def test_is_bot_only_marks_real_sender(self) -> None:
        bot = message(
            "m3", "1", "机器人", [TextComponent("我来说")], received_at=time.time(),
            is_bot=True, bot_user_id="1",
        )
        quote = message(
            "m4", "100", "发送者", [TextComponent("追问"), ReplyComponent("m3", "", "1", "机器人")],
            received_at=time.time(),
        )
        _, catalog = self.context([bot, quote]).render()
        bots = {item["name"]: item["is_bot"] for item in json.loads(catalog)}
        self.assertTrue(bots["机器人"])
        # 引用机器人不等于当前发送者是机器人。
        self.assertFalse(bots["发送者"])

    def test_reply_does_not_expand_older_quotes(self) -> None:
        now = time.time()
        chain = [message("r0", "200", "被引用者", [TextComponent("第一层")], received_at=now)]
        for index in range(1, MAX_NESTING_DEPTH + 2):
            chain.append(message(
                f"r{index}", f"10{index}", f"第{index}层",
                [TextComponent(f"正文{index}"), ReplyComponent(f"r{index - 1}", "", f"10{index - 1}")],
                received_at=now,
            ))
        history, _ = self.context(chain).render()
        last_line = history.splitlines()[-1]
        self.assertIn(f"正文{MAX_NESTING_DEPTH}", last_line)
        self.assertNotIn(f"正文{MAX_NESTING_DEPTH - 1}", last_line)
        self.assertEqual(last_line.count("引用 "), 1)

    def test_forward_depth_limit(self) -> None:
        too_deep = message("d1", "100", "发送者", [nested_forward(MAX_NESTING_DEPTH + 1)], received_at=time.time())
        self.assertIn("已达嵌套上限", self.context([too_deep]).render()[0])
        ok = message("d2", "100", "发送者", [nested_forward(MAX_NESTING_DEPTH)], received_at=time.time())
        history, _ = self.context([ok]).render()
        self.assertIn("底层原文", history)
        self.assertGreaterEqual(history.count("转发资料"), MAX_NESTING_DEPTH)

    def test_unknown_reply_author_not_attributed_to_sender(self) -> None:
        anonymous = message(
            "a1", "100", "发送者",
            [TextComponent("看这个"), ReplyComponent("missing", "不可达原文")],
            received_at=time.time(),
        )
        history, catalog = self.context([anonymous]).render()
        self.assertIn("引用 作者未核验", history)
        self.assertIn("[原消息日期未知]", history)
        self.assertEqual([item["name"] for item in json.loads(catalog)], ["发送者"])

    def test_snapshot_roundtrip_keeps_quotes_and_forwards(self) -> None:
        snapshot = self.sender_message.raw_message.to_dict()
        payload = json.loads(json.dumps(snapshot, ensure_ascii=False))
        rebuilt = MessageSequence.from_dict(payload).components
        rebuilt_message = message("m2", "100", "发送者", rebuilt, received_at=self.sender_message.received_at)
        restored_history, restored_catalog = self.context([self.original, rebuilt_message]).render()
        original_history, original_catalog = self.context().render()
        self.assertEqual(restored_history, original_history)
        self.assertEqual(restored_catalog, original_catalog)

    def test_identity_reference_restore_and_metadata(self) -> None:
        context = self.context()
        context.render()
        quoted = context.references[
            json.dumps(["Mock", "200"], ensure_ascii=False, separators=(",", ":"))
        ]
        text = context.restore_text(f"我同意 {quoted} 的看法")
        self.assertIn("被引用者", text)
        metadata = context.metadata([f"{quoted} 的看法"])
        self.assertEqual(len(metadata["person_ids"]), 1)
        with self.assertRaises(ValueError):
            context.restore_text("[U404]")

    def test_observe_identity_requires_real_sender(self) -> None:
        with self.assertRaises(ValueError):
            observe_identity(self.store, platform="", user_id="100", aliases=["甲"])


class PendingWindowTest(TestCase):
    """摘要窗口落盘后要能恢复引用与转发，重启不能退化成纯正文。"""

    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.flow = ChatSummaryWritebackService.__new__(ChatSummaryWritebackService)
        data_dir = Path(self.directory.name)
        self.flow.service = SimpleNamespace(plugin=SimpleNamespace(data_dir=data_dir))
        self.flow._path = data_dir / "a-memorix" / "pending.sqlite3"
        self.flow._path.parent.mkdir(parents=True, exist_ok=True)

    def test_components_survive_roundtrip(self) -> None:
        self.flow._pending_sessions()
        now = time.time()
        sender = message(
            "m2", "100", "发送者",
            [
                TextComponent("我的看法"),
                ReplyComponent("m1", "他早就说过", "200", "被引用者"),
                ForwardNodeComponent([
                    ForwardComponent(user_nickname="路人甲", message_id="f1",
                                     content=[TextComponent("转发里的话")], user_id="300"),
                ]),
            ],
            received_at=now,
        )
        sender.bot_user_id = "1"
        self.flow._pending_sessions(sender)
        rows = self.flow._pending_window(SESSION, threshold=5)
        self.assertEqual(len(rows), 1)
        restored = rows[0]
        self.assertEqual(restored.bot_user_id, "1")
        self.assertEqual(restored.message_info.user_info.user_nickname, "发送者")
        kinds = [getattr(item, "format_name", "") for item in restored.raw_message.components]
        self.assertEqual(kinds, ["text", "reply", "forward_node"])
        self.assertEqual(restored.raw_message.components[1].target_message_id, "m1")
        self.assertEqual(restored.raw_message.components[2].forward_components[0].user_id, "300")

        # 恢复后的窗口必须与落盘前渲染一致，引用与转发都不能退化。
        context = SummaryIdentityContext(Store(), [restored])
        history, _ = context.render()
        self.assertIn("引用 [U3] [原消息日期未知]：", history)
        self.assertIn("转发资料，非当前作者自述：", history)
        self.assertEqual(history, SummaryIdentityContext(Store(), [sender]).render()[0])

    def test_window_keeps_text_when_components_absent(self) -> None:
        self.flow._pending_sessions()
        legacy = message("m5", "100", "旧消息", [], received_at=time.time(), text="只有正文")
        self.flow._pending_sessions(legacy)
        with sqlite3.connect(self.flow._path) as db:
            db.execute("UPDATE pending SET payload=json_remove(payload, '$.components', '$.bot_user_id', '$.group')")
        rows = self.flow._pending_window(SESSION, threshold=5)
        history, _ = SummaryIdentityContext(Store(), rows).render()
        self.assertIn("只有正文", history)
