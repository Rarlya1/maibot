"""验证实际发送的文本与分段器输出一致。"""

from astrbot.api.event import MessageChain
from astrbot.api.message_components import At, Image, Plain, Reply
from astrbot.api.provider import LLMResponse
from astrbot.core.message.message_event_result import MessageEventResult, ResultContentType
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, Mock, patch

from maibot.main import MaiBot
from maibot.src.chat.replyer.gemini_output import GeminiReplyFormatError, normalize_gemini_reply
from maibot.src.chat.utils.utils import calculate_typing_time
from maibot.src.config.config import global_config
from maibot.src.config.official_configs import ResponsePostProcessConfig, ResponseSplitterConfig


class ReplyPunctuationTest(IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.splitter = ResponseSplitterConfig(enable=True)
        self.enterContext(patch.object(global_config, "response_splitter", self.splitter))
        self.enterContext(patch.object(global_config, "response_post_process", ResponsePostProcessConfig()))
        self.enterContext(patch("maibot.src.chat.utils.utils.random.random", return_value=0.9))
        self.plugin = MaiBot.__new__(MaiBot)
        self.plugin._learn_complete = AsyncMock()
        self.result = MessageEventResult(result_content_type=ResultContentType.LLM_RESULT)
        self.extras = {}
        self.event = SimpleNamespace(
            get_result=Mock(return_value=self.result), get_extra=self.extras.get, set_extra=self.extras.__setitem__
        )

    def test_gemini_reply_boundaries(self) -> None:
        for text in (
            "⌊思考过程⌉草稿\n⌈ 正文", "[:thought\n[草稿]\n]\n正文", "<THINK><analysis>草稿</analysis></think>正文",
            "<think>草稿</think>\n<thinking>草稿</thinking> 正文",
        ):
            with self.subTest(text=text):
                self.assertEqual(normalize_gemini_reply(text), "正文")
        for text in ("<think>草稿", "<think></analysis>", "<think>草稿</think>", "**思考过程**: 草稿",
                     "[:thought 未闭合]", "⌊思考过程⌉还没有正文"):
            with self.subTest(text=text), self.assertRaises(GeminiReplyFormatError):
                normalize_gemini_reply(text)
        for text in ("  我提到了思考过程：没错  ", "> <think>引用</think>", "```xml\n<think>示例</think>\n```", "思考一下"):
            self.assertEqual(normalize_gemini_reply(text), text)

    async def test_gemini_reply_hook_uses_complete_maibot_replies_only(self) -> None:
        self.event.unified_msg_origin = "Mock:GroupMessage:A"
        self.extras["planner_should_reply"] = True
        text = "<think>草稿</think>正式回复"
        response = LLMResponse("assistant", completion_text=text)
        with patch.object(global_config.debug, "gemini_reply_compatibility", False):
            await self.plugin.on_llm_response(self.event, response)
            self.assertEqual(response.completion_text, text)
        self.enterContext(patch.object(global_config.debug, "gemini_reply_compatibility", True))
        global_config.response_post_process.enable_response_post_process = False
        for skipped in (
            LLMResponse("err", completion_text=text), LLMResponse("assistant", completion_text=text, is_chunk=True),
            LLMResponse("assistant", completion_text=text, tools_call_name=["lookup"]),
        ):
            await self.plugin.on_llm_response(self.event, skipped)
            self.assertEqual(skipped.completion_text, text)
        self.extras.clear()
        await self.plugin.on_llm_response(self.event, response)
        self.assertEqual(response.completion_text, text)
        self.extras["planner_should_reply"] = True
        await self.plugin.on_llm_response(self.event, response)
        self.assertEqual(response.completion_text, "正式回复")
        image = Image.fromURL("https://example.org/cat.png")
        response = LLMResponse("assistant", result_chain=MessageChain([
            Plain("<thi"), Plain("nk>草稿</think> 左"), image, Plain("右 "),
        ]))
        await self.plugin.on_llm_response(self.event, response)
        self.assertEqual(response.result_chain.chain, [Plain("左"), image, Plain("右")])
        response = LLMResponse("assistant", completion_text="不得回退", result_chain=MessageChain([Plain("<think>草稿"), image]))
        await self.plugin.on_llm_response(self.event, response)
        self.assertIsNone(response.result_chain)
        self.assertEqual(response.completion_text, "")

    async def test_single_rule_segment_preserves_attachments(self) -> None:
        quote, mention, image = Reply(id="1"), At(qq="2"), Image.fromURL("https://example.org/a.png")
        for text, expected in (
            ("我不知道。", "我不知道"), ("原来如此，", "原来如此"), ("好。", "好。"),
            ("真的吗？", "真的吗？"), ("当然！", "当然！"), ('他说"你好。"。', '他说"你好。"'),
        ):
            with self.subTest(text=text):
                self.result.chain = [quote, mention, Plain(text), image]
                await self.plugin.on_split_reply(self.event)
                self.assertEqual(self.result.chain, [quote, mention, Plain(expected), image])
                self.assertFalse(self.extras)

    async def test_rule_split_and_merge(self) -> None:
        image = Image.fromURL("https://example.org/a.png")
        self.result.chain = [Plain("先吃饭，稍后见。"), image]
        await self.plugin.on_split_reply(self.event)
        self.assertEqual(self.result.chain, [Plain("先吃饭")])
        self.assertEqual(self.extras["planner_split_rest"], ["稍后见"])
        self.assertEqual(self.extras["planner_split_tail"], [image])
        self.splitter.max_split_num = 1
        self.extras.clear()
        self.result.chain = [Plain("先吃饭，稍后见。")]
        await self.plugin.on_split_reply(self.event)
        self.assertEqual(self.result.chain, [Plain("先吃饭，稍后见")])
        self.assertFalse(self.extras)

    async def test_llm_comma_is_only_restored_inside_merged_segment(self) -> None:
        self.splitter.mode = "llm"
        self.result.chain = [Plain("知道了，")]
        await self.plugin.on_split_reply(self.event)
        self.assertEqual(self.result.chain, [Plain("知道了")])
        self.splitter.max_length = 5
        self.plugin._learn_complete.return_value = '["先吃饭,", "稍后见."]'
        self.result.chain = [Plain("先吃饭， 稍后见。")]
        await self.plugin.on_split_reply(self.event)
        self.assertEqual(self.result.chain, [Plain("先吃饭")])
        self.assertEqual(self.extras["planner_split_rest"], ["稍后见。"])
        self.splitter.max_split_num = 1
        self.extras.clear()
        self.result.chain = [Plain("先吃饭， 稍后见。")]
        await self.plugin.on_split_reply(self.event)
        self.assertEqual(self.result.chain, [Plain("先吃饭， 稍后见。")])
        self.assertFalse(self.extras)

    async def test_llm_no_split_and_invalid_result(self) -> None:
        self.splitter.mode = "llm"
        self.splitter.max_length = 3
        for model_output, expected in (
            ("no_split", "我知道了"), ('["no_split"]', "我知道了"),
            ('["我知道了，"]', "我知道了"), ('["我改写了，"]', "我知道了，"),
            ("不是数组", "我知道了，"), ("[2]", "我知道了，"),
        ):
            self.plugin._learn_complete.return_value = model_output
            self.result.chain = [Plain("我知道了，")]
            await self.plugin.on_split_reply(self.event)
            self.assertEqual(self.result.chain, [Plain(expected)])
            self.assertFalse(self.extras)

    async def test_bracket_setting_and_kaomoji_protection(self) -> None:
        self.splitter.enable_kaomoji_protection = True
        for remove, expected in [(True, "你好(｡･ω･｡)"), (False, "你好（挥手）(｡･ω･｡)")]:
            with patch.object(global_config.response_post_process, "remove_bracket_content", remove):
                self.result.chain = [Plain("你好（挥手）(｡･ω･｡)")]
                await self.plugin.on_split_reply(self.event)
                self.assertEqual(self.result.chain, [Plain(expected)])

    def test_typing_multiplier_and_single_character(self) -> None:
        for speed in (0, 1, 2):
            with patch.object(global_config.response_post_process, "typing_speed", speed):
                self.assertAlmostEqual(calculate_typing_time("嗯"), 1.2 if speed else 0)
                self.assertAlmostEqual(calculate_typing_time("好a"), 0.45 * speed)
                self.assertAlmostEqual(calculate_typing_time("", is_image=True), speed)

    async def test_disabled_and_non_llm_replies(self) -> None:
        self.result.chain = [Plain("不用改。")]
        for option in (
            patch.object(self.splitter, "enable", False),
            patch.object(global_config.response_post_process, "enable_response_post_process", False),
            patch.object(self.result, "result_content_type", ResultContentType.GENERAL_RESULT),
            patch.object(self.result, "result_content_type", ResultContentType.STREAMING_RESULT),
        ):
            with option:
                await self.plugin.on_split_reply(self.event)
                self.assertEqual(self.result.chain, [Plain("不用改。")])
