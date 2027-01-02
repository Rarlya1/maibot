"""入站表情段语义：平台名称/描述优先、仅 ID 保留可区分 ID、真实表情图按表情库识别。"""

from astrbot.api.message_components import Face, Image, Plain
from astrbot.core.message.components import ComponentType
from io import BytesIO
from pathlib import Path
from PIL import Image as PILImage
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, patch
import asyncio
import hashlib

from maibot.astrbot_compat.event.message_adapter import compose_message_text, face_text, raw_face_payloads
from maibot.astrbot_compat.event.image_processor import process_face_message, process_image_message
from maibot.src.emoji_system.emoji_manager import EmojiManager
from maibot.src.storage import MemoryStore


def _event(components, raw_message=None):
    """构造只带渲染与取图所需字段的事件替身。"""
    extras = {}
    return SimpleNamespace(
        get_messages=lambda: list(components),
        get_self_id=lambda: "",
        get_message_str=lambda: "",
        message_obj=SimpleNamespace(raw_message=raw_message or {}),
        set_extra=lambda key, value: extras.__setitem__(key, value),
        extras=extras,
    )


def _png(color: str) -> bytes:
    buffer = BytesIO()
    PILImage.new("RGB", (2, 2), color).save(buffer, format="PNG")
    return buffer.getvalue()


class IncomingEmojiTest(IsolatedAsyncioTestCase):
    def test_face_uses_platform_name_then_raw_description_then_id(self) -> None:
        named = SimpleNamespace(type=ComponentType.Face, id=14, name="微笑")
        self.assertEqual(face_text(named), "[表情包: 微笑]")
        self.assertEqual(face_text(Face(id=14), {"summary": "doge"}), "[表情包: doge]")
        self.assertEqual(face_text(Face(id=14)), "[表情包: 表情14]")
        # 仅 ID 时不同表情必须渲染成不同文本，不能统一成占位或当作哈希。
        self.assertNotEqual(face_text(Face(id=14)), face_text(Face(id=15)))
        self.assertEqual(face_text(SimpleNamespace(type=ComponentType.Face, id="")), "[表情包]")

    def test_compose_message_text_aligns_raw_face_segments(self) -> None:
        raw = {"message": [
            {"type": "text", "data": {"text": "看图"}},
            {"type": "face", "data": {"id": 14, "summary": "微笑"}},
            {"type": "face", "data": {"id": 124}},
        ]}
        event = _event([Plain("看图"), Face(id=14), Face(id=124)], raw)
        self.assertEqual(raw_face_payloads(event), [{"id": 14, "summary": "微笑"}, {"id": 124}])
        self.assertEqual(compose_message_text(event, "[图片]"), "看图[表情包: 微笑][表情包: 表情124]")

    async def test_real_emoji_image_uses_emoji_description_once(self) -> None:
        root = Path(self.enterContext(TemporaryDirectory()))
        store = MemoryStore(root / "features.db")
        self.addCleanup(store.close)
        describer = AsyncMock(return_value='{"is_emoji":true,"emotion_tags":["开心"],"content_tags":["猫"]}')
        manager = EmojiManager(store, root / "cache", describer=describer)
        self.addAsyncCleanup(manager.shutdown)
        payload = _png("red")
        path = root / "cat.png"
        path.write_bytes(payload)
        self.enterContext(patch.object(Image, "convert_to_file_path", return_value=str(path)))

        raw = {"message": [{"type": "mface", "data": {"id": 1, "url": "https://example.invalid/sticker.png"}}]}
        event = _event([Face(id=1)], raw)
        self.assertEqual(await process_face_message(event, manager), ["[表情包: 开心、猫]"])
        self.assertEqual(describer.await_count, 1)
        digest = hashlib.sha256(payload).hexdigest()[:32]
        self.assertEqual(store.get_emoji(digest)["content_tags"], ["猫"])

        # 同一张表情再次入站走缓存，不重复识别。
        again = _event([Face(id=1)], raw)
        self.assertEqual(await process_face_message(again, manager), ["[表情包: 开心、猫]"])
        self.assertEqual(describer.await_count, 1)

    async def test_id_only_face_does_not_hit_emoji_cache(self) -> None:
        root = Path(self.enterContext(TemporaryDirectory()))
        store = MemoryStore(root / "features.db")
        self.addCleanup(store.close)
        manager = EmojiManager(store, root / "cache", describer=AsyncMock())
        self.addAsyncCleanup(manager.shutdown)
        event = _event([Face(id=14)], {"message": [{"type": "face", "data": {"id": 14}}]})
        self.assertEqual(await process_face_message(event, manager), ["[表情包: 表情14]"])
        self.assertEqual(store.list_emojis(), [])

    async def test_face_image_is_not_returned_as_normal_image(self) -> None:
        root = Path(self.enterContext(TemporaryDirectory()))
        store = MemoryStore(root / "features.db")
        self.addCleanup(store.close)
        describer = AsyncMock(return_value='{"is_emoji":true,"emotion_tags":["高兴"],"content_tags":["狗"]}')
        manager = EmojiManager(store, root / "cache", describer=describer)
        self.addAsyncCleanup(manager.shutdown)
        path = root / "emoji.png"
        path.write_bytes(_png("blue"))
        self.enterContext(patch.object(Image, "convert_to_file_path", return_value=str(path)))
        raw = {"message": [{"type": "face", "data": {"id": 2}}, {"type": "mface", "data": {"url": "https://example.invalid/sticker.png"}}]}
        event = _event([Plain("哈"), Face(id=2)], raw)
        text, images = await process_image_message(event, None, {"emoji_manager": manager})
        self.assertEqual(text, "哈[表情包: 表情2][表情包: 高兴、狗]")
        self.assertEqual(images, [])

    async def test_await_description_reads_background_tags(self) -> None:
        root = Path(self.enterContext(TemporaryDirectory()))
        store = MemoryStore(root / "features.db")
        self.addCleanup(store.close)
        describer = AsyncMock(return_value='{"is_emoji":true,"emotion_tags":["疑惑"],"content_tags":["狗"]}')
        manager = EmojiManager(store, root / "cache", describer=describer)
        self.addAsyncCleanup(manager.shutdown)
        payload = _png("green")
        self.assertIsNone(await manager.get_emoji_description(emoji_bytes=payload, wait_for_build=False))
        self.assertEqual(await manager.await_description(hashlib.sha256(payload).hexdigest()), ("疑惑、狗", ["疑惑"]))
        self.assertEqual(describer.await_count, 1)

    async def test_cancelled_waiter_does_not_cancel_shared_emoji_description(self) -> None:
        root = Path(self.enterContext(TemporaryDirectory()))
        store = MemoryStore(root / "features.db")
        self.addCleanup(store.close)
        started = asyncio.Event()
        finish = asyncio.Event()

        async def describe(*args, **kwargs):
            started.set()
            await finish.wait()
            return '{"is_emoji":true,"emotion_tags":["疑惑"],"content_tags":["狗"]}'

        manager = EmojiManager(store, root / "cache", describer=describe)
        self.addAsyncCleanup(manager.shutdown)
        payload = _png("green")
        digest = hashlib.sha256(payload).hexdigest()
        task = asyncio.create_task(manager.get_emoji_description(emoji_bytes=payload))
        await asyncio.wait_for(started.wait(), 3)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        finish.set()
        self.assertEqual(await manager.get_emoji_description(emoji_hash=digest), ("疑惑、狗", ["疑惑"]))

    async def test_only_tagged_images_are_emoji_and_order_is_preserved(self) -> None:
        root = Path(self.enterContext(TemporaryDirectory()))
        store = MemoryStore(root / "features.db")
        self.addCleanup(store.close)
        manager = EmojiManager(store, root / "emojis")
        self.addAsyncCleanup(manager.shutdown)
        sticker, photo = root / "sticker.png", root / "photo.png"
        sticker.write_bytes(_png("green"))
        photo.write_bytes(_png("blue"))
        digest = await manager.ensure_emoji_saved(sticker.read_bytes())
        store.update_emoji_tags(digest, emotion_tags=["高兴"], content_tags=["狗"])
        await manager.ensure_emoji_saved(photo.read_bytes())
        images = [Image.fromFileSystem(sticker), Image.fromFileSystem(photo)]
        event = _event([images[0], Plain("然后"), images[1], images[0]])
        vision = AsyncMock()
        vision.get_image_description.return_value = ""
        text, remaining = await process_image_message(event, None, {
            "emoji_manager": manager, "image_manager": vision, "image_wait_timeout": 0,
        })
        self.assertEqual(text, "[表情包: 高兴、狗]然后[图片][表情包: 高兴、狗]")
        self.assertEqual(remaining, [images[1]])
        self.assertEqual(len(event.extras["maibot_image_hashes"]), 3)
        vision.get_image_description.assert_awaited_once()
