from io import BytesIO
from pathlib import Path
from PIL import Image
from unittest.mock import patch
import hashlib

from maibot.src.chat.message_receive.image_receive_compressor import (
    ReceivedImage,
    _process_image_components,
    process_received_images_in_message,
)
from maibot.src.common.data_models.message_component_data_model import (
    EmojiComponent,
    ForwardComponent,
    ForwardNodeComponent,
    ImageComponent,
    MessageSequence,
    TextComponent,
)
from maibot.src.config.config import global_config


def _build_large_png() -> bytes:
    image = Image.effect_noise((1024, 1024), 100).convert("RGB")
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def test_receive_image_compression_updates_binary_and_hash() -> None:
    original_bytes = _build_large_png()
    target_size = 100 * 1024
    component = ImageComponent(binary_hash="original-hash", binary_data=original_bytes)

    report = _process_image_components([component], target_size, "compress")

    assert report.compressed_count == 1
    assert report.original_bytes == len(original_bytes)
    assert report.compressed_bytes == len(component.binary_data)
    assert len(component.binary_data) <= target_size
    assert component.binary_hash == hashlib.sha256(component.binary_data).hexdigest()

    Image.open(BytesIO(component.binary_data)).verify()


def test_receive_image_discard_removes_oversized_image() -> None:
    original_bytes = _build_large_png()
    target_size = 100 * 1024
    image_component = ImageComponent(binary_hash="original-hash", binary_data=original_bytes)
    text_component = TextComponent("保留文本")
    components = [text_component, image_component]

    report = _process_image_components(components, target_size, "discard")

    assert report.compressed_count == 0
    assert report.discarded_count == 1
    assert report.discarded_bytes == len(original_bytes)
    assert components == [text_component]


def test_visual_oversized_image_handling_defaults() -> None:
    visual_config = global_config.visual

    assert visual_config.handle_oversized_images is True
    assert visual_config.max_image_size_mb == 16.0
    assert visual_config.oversized_image_handle_method == "compress"


def test_receive_image_emoji_discard_and_forward_merge() -> None:
    original_bytes = _build_large_png()
    target_size = 100 * 1024
    image_component = ImageComponent(binary_hash="image-hash", binary_data=original_bytes)
    emoji_component = EmojiComponent(binary_hash="emoji-hash", binary_data=original_bytes)
    text_component = TextComponent("转发节点")
    forward = ForwardNodeComponent([
        ForwardComponent(user_nickname="甲", message_id="f1", content=[text_component, image_component, emoji_component]),
    ])
    components = [text_component, forward]

    report = _process_image_components(components, target_size, "discard")

    assert report.discarded_count == 2
    assert report.discarded_bytes == len(original_bytes) * 2
    assert components == [text_component, forward]
    assert forward.forward_components[0].content == [text_component]


def test_receive_image_sequence_and_received_image_compatibility() -> None:
    original_bytes = _build_large_png()
    image_component = ImageComponent(binary_hash="image-hash", binary_data=original_bytes)
    sequence = MessageSequence([])
    sequence.components.append(image_component)
    received = ReceivedImage(None, Path("test.png"), original_bytes, "original", 0)
    with patch.multiple(
        global_config.visual,
        handle_oversized_images=True,
        max_image_size_mb=0.1,
        oversized_image_handle_method="discard",
    ):
        sequence_report = process_received_images_in_message(sequence)
        payloads = [received]
        received_report = process_received_images_in_message(payloads)

    assert sequence_report.discarded_count == 1
    assert sequence.components == []
    assert received_report.discarded_count == 1
    assert payloads == []
    assert received.binary_hash == "original"
