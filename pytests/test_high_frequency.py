"""原始发言按会话累计词频，参考只给可见并命中的黑话加权。"""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from maibot.astrbot_compat.adapters.compaction import project_chat_messages
from maibot.src.chat.message_receive.message import MessageInfo, SessionMessage, UserInfo
from maibot.src.common.data_models.message_component_data_model import (
    ForwardComponent, ForwardNodeComponent, ImageComponent, MessageSequence, ReplyComponent, TextComponent,
)
from maibot.src.maisaka.context.messages import SessionBackedMessage
from maibot.src.maisaka.jargon_context_matcher import (
    _load_high_frequency_terms,
    build_jargon_reference_message,
    extract_jargon_reference_contents,
    match_jargons_for_context,
)
from maibot.src.services.message_word_frequency_service import (
    load_high_frequency_terms,
    update_high_frequency_terms_from_context_messages,
)
from maibot.src.storage import MemoryStore


class HighFrequencyTest(TestCase):
    def setUp(self) -> None:
        self.path = Path(self.enterContext(TemporaryDirectory())) / "features.db"
        self.store = MemoryStore(self.path)
        self.addCleanup(self.store.close)

    def message(self, message_id: str, text: str, session_id: str = "A", **kwargs) -> SessionBackedMessage:
        original = SessionMessage(
            session_id=session_id, message_id=message_id, raw_message=MessageSequence([]).text(text),
            processed_plain_text="rendered rendered", **kwargs,
        )
        return SessionBackedMessage.from_session_message(
            original, raw_message=MessageSequence([]).text("expanded expanded"), visible_text="planner planner",
        )

    def test_user_messages_only_and_persistence(self) -> None:
        first = self.message("1", "Alpha beta alpha @ignore https://example.com")
        second = self.message("2", "alpha beta")
        bot = self.message("3", "gamma gamma", is_bot=True)
        update_high_frequency_terms_from_context_messages(self.store, [first, first, second, bot])
        update_high_frequency_terms_from_context_messages(self.store, [first])
        reopened = MemoryStore(self.path)
        self.addCleanup(reopened.close)
        terms = load_high_frequency_terms(reopened, "A")
        self.assertEqual(terms["alpha"], {"count": 5, "rank": 1})
        self.assertEqual(terms["alpha beta"]["count"], 2)
        self.assertNotIn("gamma", terms)
        self.assertEqual(load_high_frequency_terms(reopened, "B"), {})
        rows = reopened._conn.execute("SELECT * FROM high_frequency_terms ORDER BY rank").fetchall()
        self.assertEqual(rows[0]["message_count"], 3)
        self.assertAlmostEqual(sum(row["frequency"] for row in rows), 1.0)
        self.assertAlmostEqual(sum(row["message_frequency"] for row in rows), 1.0)
        update_high_frequency_terms_from_context_messages(reopened, [first], max_terms=1)
        self.assertEqual(load_high_frequency_terms(reopened, "A"), {"alpha": {"rank": 1, "count": 7}})

    def test_original_top_level_text_deduplicates_per_session_and_excludes_non_user_sources(self) -> None:
        first = self.message("1", "alpha")
        first.original_message.raw_message.components.extend([
            ImageComponent(binary_hash="img", content="image image"), ReplyComponent(target_message_id="2"),
            ForwardNodeComponent([ForwardComponent("甲", "3", [TextComponent("forward forward")])]),
            TextComponent("  alpha  "),
        ])
        assistant = self.message("4", "assistant assistant")
        assistant.source_kind = "assistant"
        messages = [
            first, self.message("1", "duplicate duplicate"), self.message("1", "beta beta", "B"),
            self.message("2", "notify notify", is_notify=True), self.message("3", "empty empty", ""), assistant,
            self.message("5", "robot robot", bot_user_id="bot", message_info=MessageInfo(UserInfo("bot", "麦麦"))),
            first.original_message,
        ]
        learned = []
        count = update_high_frequency_terms_from_context_messages(self.store, messages, learned_contents=learned)
        self.assertEqual(count, 2)
        self.assertEqual(learned, ["alpha（2 次）", "beta（2 次）"])
        self.assertEqual(load_high_frequency_terms(self.store, "A"), {"alpha": {"count": 2, "rank": 1}})
        self.assertEqual(load_high_frequency_terms(self.store, "B"), {"beta": {"count": 2, "rank": 1}})

    def test_term_cache_is_scoped_to_store_and_chat_and_expires_at_sixty_seconds(self) -> None:
        other = MemoryStore(self.path.parent / "other.db")
        self.addCleanup(other.close)
        clock = self.enterContext(patch("maibot.src.maisaka.jargon_context_matcher.time.monotonic", return_value=100.0))
        first = self.message("1", "alpha alpha")
        update_high_frequency_terms_from_context_messages(self.store, [first])
        terms = _load_high_frequency_terms(self.store, "A")
        self.assertEqual(terms["alpha"].occurrence_count, 2)
        self.assertEqual(_load_high_frequency_terms(self.store, "B"), {})
        self.assertEqual(_load_high_frequency_terms(other, "A"), {})
        update_high_frequency_terms_from_context_messages(self.store, [first])
        clock.return_value = 159.9
        self.assertIs(_load_high_frequency_terms(self.store, "A"), terms)
        clock.return_value = 160.0
        self.assertEqual(_load_high_frequency_terms(self.store, "A")["alpha"].occurrence_count, 4)

    def test_reference_excludes_only_existing_terms_after_ranking(self) -> None:
        for word in ("alpha", "beta"):
            row = self.store.upsert_jargon("A", word)
            self.store.update_jargon(row["id"], "示例", is_jargon=True)
        history = project_chat_messages([{"role": "user", "content": "alpha beta"}], "A")
        existing = extract_jargon_reference_contents(["普通要求：不匹配", "<jargon>\n1. ALPHA：旧含义"])
        self.assertEqual(existing, {"ALPHA"})
        text = build_jargon_reference_message(
            store=self.store, session_id="A", context_messages=history, excluded_contents=existing,
        )
        self.assertEqual(text.jargon_entries, (("beta", "示例"),))
        self.assertIsNone(text.remaining_uses_value)
        self.assertTrue(text.processed_plain_text.startswith("<jargon>\n"))
        self.assertEqual(extract_jargon_reference_contents([text]), {"beta"})
        self.assertEqual(extract_jargon_reference_contents([text.processed_plain_text]), {"beta"})
        self.assertIsNone(build_jargon_reference_message(
            store=self.store, session_id="A", context_messages=history, excluded_contents=existing, limit=1,
        ))

    def test_visible_match_and_persistent_weight(self) -> None:
        for word in ("alpha", "beta"):
            row = self.store.upsert_jargon("A", word)
            self.store.update_jargon(row["id"], "示例", is_jargon=True)
        message = self.message("1", "beta beta")
        update_high_frequency_terms_from_context_messages(self.store, [message])
        for text, expected in (("alpha beta", ["beta", "alpha"]), ("alpha", ["alpha"])):
            matches = match_jargons_for_context(
                store=self.store, session_id="A", context_messages=project_chat_messages([{"role": "user", "content": text}], "A"),
            )
            self.assertEqual([item.content for item in matches], expected)
