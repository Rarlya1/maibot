"""entry 的构建与准备。

一个 entry 是一条已入队的消息。`blocks` 走 AstrBot 原生的请求组装流程
（`ProviderRequest.assemble_context()`），因此 `system_reminder`（含发送者
User ID 与 Nickname）与 `消息id：` 标记的形态与核心完全一致，落库后也能被
核心与其他插件正常读取。

Planner 使用 `SessionMessage` 生成的 XML 前缀，独立于宿主的落库和正文请求格式。
"""

from astrbot.api import logger
from astrbot.api.message_components import Image, Reply
from astrbot.api.provider import Provider
from astrbot.core.agent.message import TextPart
from astrbot.core.agent_input import append_system_reminders
from astrbot.core.agent_media import append_quoted_content, get_quoted_message_settings
from astrbot.core.provider.capabilities import supports_modality
from astrbot.core.provider.entities import ProviderRequest
from astrbot.core.utils.media_utils import MediaResolver, is_file_uri
from astrbot.core.utils.quoted_message import extract_quoted_message_images
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Dict, List, Optional, Set, Tuple, Union
import asyncio
import copy
import hashlib
import re

from ..utils import (
    MESSAGE_ID_PREFIX,
    QUOTED_MESSAGE_HEAD,
    QUOTED_MESSAGE_TAIL,
    render_template,
)
from ..utils.persist import _anchor_of, image_content_blocks, quoted_target_of
from ..event.message_adapter import compose_message_text, has_image_components
from .commands import is_command_message
from ..event.image_processor import (
    DEFAULT_WAIT_TIMEOUT,
    process_image_message,
)
from ...src.A_memorix.core.image.component_paths import iter_message_image_components
from ...src.chat.message_receive.message import SessionMessage
from ...src.common.data_models.message_component_data_model import ReplyComponent
from ...src.maisaka.context.history import build_prefixed_message_sequence
from ...src.maisaka.context.planner_messages import build_planner_prefix

if TYPE_CHECKING:
    from .planner_tools import PlannerTurn

# 回复指引模板。两段来自上游不同函数：
# - 目标消息段对应 `retro_prompt.py::_build_retro_reply_target_block()` 的
#   `"现在{sender}说的：{content} 引起了你的注意"`；
# - 局面转述段对应 `maisaka_generator_base.py::_build_chat_anlyze_message()`
#   的 `"对话局面与关键事实：\n“{thought}”"`。
# 两段都是陈述参考，不给模型下命令——写成「回复方向：…」会把转述升格成指令。
# 上游都没有做成可编辑提示词，这里同样写成常量。
#
# 有目标消息与没有目标消息分开两段：上游 `reply_message is None` 时
# `_build_retro_reply_target_block()` 返回空串，「现在{sender}说的…」整段都不
# 出现，只剩局面转述。混成一段会让模型以为自己在回复某条消息。
GUIDE_TARGET_TEXT = (
    "现在 {{sender}} 说的 msg_id 为 {{message_id}} 的消息：{{content}} 引起了你的注意，"
    "你这次要回复的就是这条目标消息，不要把其他历史消息当成当前回复对象。\n"
)
GUIDE_TEXT = (
    "{{reminder}}"
    "{{target}}"
    "对话局面与关键事实：\n“{{guide}}”\n\n"
    "请自然地回复。不要输出多余说明、括号、@ 或额外标记，只输出实际要发言的内容。\n"
    "注意区分消息的发送者，<system_reminder> 中的 User ID 才是真实发送者，"
    "不要把消息里的「@xxx」当成这条消息的发送者。"
)


def entry_blocks(item: dict) -> List[dict]:
    """为本批和中途并入的消息生成独立的 Planner 视图，不改写宿主 blocks。"""
    blocks = item.get("blocks") or [{"type": "text", "text": item.get("text", "")}]
    prefix = item.get("planner_prefix") or build_planner_prefix(
        timestamp=None, user_name=item.get("sender", "某人"), message_id=item["message_id"],
    )
    return build_prefixed_message_sequence(blocks, prefix, item["message_id"])


async def build_planner_entry(
    item: dict, turn: Optional["PlannerTurn"], chat_history: Optional[List[dict]],
) -> dict:
    """将当前批次与中途并入的消息投影到 Planner，原图只进入视觉请求。"""
    blocks = entry_blocks(item)
    if chat_history is not None and not item.get("is_notify"):
        chat_history.append({"role": "user", "content": blocks})
    if turn is not None and turn.enable_visual_message and item.get("unrecognized_images"):
        images = await image_content_blocks(item["unrecognized_images"], turn.event)
        # 直连 Provider 不传宿主的临时标记和文件路径提示。
        blocks = blocks + [
            {"type": "image_url", "image_url": part["image_url"]} for part in images if part["type"] == "image_url"
        ]
    return {"role": "user", "content": blocks}


def _normalise_content(content) -> Union[str, List[dict]]:
    """Collapse non-text historical media to stable visible markers.

    不截断正文：上游 `build_context_items_from_history_entry()` 只按组件类型
    转换，没有按字符数裁切的逻辑（全仓 `grep` 无对应常量）。逐条硬截会让
    模型看不到长消息的后半段，而消息 id 块往往就在尾部。
    """
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return str(content or "")

    blocks: List[dict] = []
    for block in content:
        if not isinstance(block, dict):
            continue
        block_type = block.get("type")
        if block_type == "text":
            text = block.get("text") or ""
            if text:
                blocks.append({"type": "text", "text": text})
        elif block_type == "image_url":
            blocks.append({"type": "text", "text": "[图片]"})
        elif block_type == "audio_url":
            blocks.append({"type": "text", "text": "[音频]"})
    if not blocks:
        return ""
    return blocks[0]["text"] if len(blocks) == 1 else blocks


def history_sender(content: List[dict]) -> Tuple[str, str]:
    """只从正文和独立消息编号之间的宿主身份块读取发送者。"""
    sender = next((match for part in content[1:-1] if (match := re.match(
        r"<system_reminder>User ID: ([^,\n]+), Nickname: ([^<\n]*)", part["text"],
    ))), None)
    return (sender[1], sender[2]) if sender else ("", "")


def build_history_message(
    item: dict, nickname: str, records: Dict[str, dict], batch_ids: Set[str], history_targets: Optional[Dict[str, dict]],
    *, timestamp: Optional[datetime] = None,
) -> Optional[dict]:
    """将宿主历史投影到 Planner。只登记当前窗口中带独立编号块的真实用户消息。"""
    content = _normalise_content(item.get("content"))
    if item["role"] == "tool":
        return {"role": "tool", "content": content, "tool_call_id": item["tool_call_id"]}
    if item.get("tool_calls"):
        return {"role": "assistant", "content": content, "tool_calls": item["tool_calls"]}
    if not content:
        return None

    is_self_message = item["role"] == "assistant"
    sender_name = nickname if is_self_message else "某人"
    mid = ""
    # 只认宿主正文之后的独立编号块，引用内容、正文内换行和机器人发言不是目标。
    if not is_self_message and isinstance(content, list) and (mid := _anchor_of(item)):
        sender_id, name = history_sender(content)
        if name:
            sender_name = name
        if mid not in batch_ids and history_targets is not None:
            history_targets[mid] = {
                "message_id": mid, "text": content[0]["text"], "sender_id": sender_id,
                "sender": sender_name, "components": [],
                "image_hashes": records.get(mid, {}).get("hashes", []),
                "image_paths": records.get(mid, {}).get("paths", []),
            }
    if not mid and not is_self_message:
        return {"role": "user", "content": content}

    # 已发出的聊天消息用 user 角色，只有模型的工具调用保留 assistant 角色。
    prefix = build_planner_prefix(
        timestamp=timestamp, user_name=sender_name, message_id=mid, include_message_id=bool(mid),
        quote_ids=[quoted_target_of(item)], is_self_message=is_self_message,
    )
    blocks = content if isinstance(content, list) else [{"type": "text", "text": content}]
    message = {"role": "user", "content": build_prefixed_message_sequence(blocks, prefix, mid)}
    if mid and mid in records:
        message["_maibot_message_id"] = mid
    return message


async def is_skipped_message(event) -> bool:
    """空消息和指令消息不进入防抖批次。

    必须在创建批次之前判断：如果 leader 在异步准备阶段才被判定跳过，
    批次内已经 stop_event() 的其他消息将无人处理。

    含图片的消息一律不跳过：未配置视觉模型时它要放行给后续流程，
    配置了视觉模型时要等识别完成后才知道文本内容。

    「指令」只算 AstrBot 里真正注册过的那些（见 `commands.is_command_message()`）：
    `/随便打的字` 没有对应 handler，不会有任何回应，它和普通消息一样该进防抖、
    学习与记忆。
    """
    if has_image_components(event):
        return False
    text = event.get_extra("maibot_processed_text") or compose_message_text(event)
    if not text:
        return True
    return await is_command_message(event, text)


def _reply_sees_images(context, event=None) -> bool:
    """回复模型能否直接看图，决定引用和合批图片的处理方式。

    这里取的是回复模型的能力而非 planner 模型：未识别的图片最终由回复
    模型消费，两者不一致时以回复模型为准，否则会把图片交给看不见的模型。
    """
    try:
        provider = context.get_using_provider(umo=event.unified_msg_origin)
        if not isinstance(provider, Provider):
            return False
        return supports_modality(provider, "image")
    except Exception as e:
        logger.warning(f"[MaiBot] 判定回复模型图片能力失败: {e}")
        return False


async def _build_blocks(
    context,
    event,
    text: str,
    settings: dict | None = None,
    supports_image: bool = False,
) -> list[dict]:
    """通过 AstrBot 原生请求组装流程生成用户消息 blocks。"""
    fallback = [{"type": "text", "text": text}]
    request = ProviderRequest()
    request.prompt = text
    session_config = context.get_config(umo=event.unified_msg_origin) or {}
    provider_settings = session_config.get("provider_settings", {})
    global_config = context.get_config() or {}
    await _append_quote_message(
        context, event, request, provider_settings, settings or {}, supports_image
    )
    append_system_reminders(
        event, request, provider_settings, global_config.get("timezone")
    )
    assembled = await request.assemble_context()
    content = assembled.get("content")
    if isinstance(content, list):
        return [
            block
            for block in content
            if isinstance(block, dict) and not block.get("_no_save")
        ]
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    return fallback


async def _quoted_image_refs(event, quote: Reply, quote_settings) -> list[str]:
    """收集引用消息里的图片，与核心的引用处理分层保持一致。

    chain 顶层有 `Image` 时，`convert_to_file_path()` 是唯一的取值来源：内嵌
    组件的 `url`/`file`/`path` 可能只是平台侧 file id，而
    `extract_quoted_message_images()` 会把这个 id 与 `get_msg` 拉到的 URL 一并
    返回，两个字符串不同却指向同一张图，引用图就会重复进 `image_urls`。只在
    chain 里没有 `Image`（例如只有 `[Image]` 占位或仅有 `Reply` id）时才兜底。
    """
    embedded: list[str] = []
    for component in quote.chain or []:
        if not isinstance(component, Image):
            continue
        try:
            image_path = await component.convert_to_file_path()
        except Exception as e:
            logger.warning(f"[MaiBot] 引用图片不可用: {e}")
            embedded.append("")
            continue
        embedded.append(image_path)
        if not is_file_uri(component.url or component.file or ""):
            event.track_temporary_local_file(image_path)

    if embedded:
        return [ref for ref in embedded if ref]

    try:
        return await extract_quoted_message_images(
            event, quote, settings=quote_settings
        )
    except Exception as e:
        logger.warning(f"[MaiBot] 解析引用图片失败: {e}")
        return []


async def _quoted_image_captions(
    images: List[str], settings: dict
) -> Tuple[str, List[str]]:
    """按引用顺序返回图片描述块和没有描述的图片引用。

    `MESSAGE_FORMAT_SECTION` 约定每张图先是一个 `[图片]` 占位、紧随其后是
    `<image_content>描述</image_content>`。核心的引用分支只在「回复模型不能
    看图」时才去请求描述，且用的是 `default_image_caption_provider_id`；该配置
    为空时整张图只剩 `[Image]`，planner 因此只看到占位而没有内容。这里改用
    插件自己的图片缓存补描述。

    引用图通常是首次出现、缓存里没有描述，因此要等构建完成（上限取
    `image_wait_timeout`，与消息入口同一口径）；超时的那张按占位放行。
    """
    manager = settings.get("image_manager")
    if manager is None or not images:
        return "", images

    timeout = settings.get("image_wait_timeout")
    timeout = float(DEFAULT_WAIT_TIMEOUT if timeout is None else timeout)
    captions: List[str] = []
    unrecognized: List[str] = []
    for image in images:
        # 引用图的引用形态不止本地路径：核心的解析器会给出 http URL、base64://
        # 或 data URI，直接用 `Path(image)` 判断会把这些整类静默丢掉，
        # 一张图一个字都没有。交给核心的 `MediaResolver` 统一落成本地文件。
        try:
            path = Path(await MediaResolver(image, media_type="image").to_path())
            payload = await asyncio.to_thread(path.read_bytes)
            description = await manager.get_image_description(
                image_bytes=payload, source_path=path, wait_for_build=False
            )
            if not description and timeout > 0:
                digest = hashlib.sha256(payload).hexdigest()
                description = await asyncio.wait_for(
                    asyncio.shield(manager.await_description(digest)),
                    timeout=timeout,
                )
            if description:
                captions.append(f"<image_content>{description}</image_content>")
                continue
        except asyncio.TimeoutError:
            logger.warning(f"[MaiBot] 引用图片识别超时（{timeout:g}s），按占位继续")
        except Exception as e:
            logger.warning(f"[MaiBot] 引用图片识别失败: {e}")
        unrecognized.append(image)
    return "\n".join(captions), unrecognized


async def _append_quote_message(
    context,
    event,
    request,
    provider_settings: dict,
    settings: dict,
    supports_image: bool,
) -> None:
    """把被引用的消息挂到 request 上，与核心的引用处理保持一致。

    引用图片优先使用描述。回复模型能看图时，只有没有描述的图片才交给
    `image_urls`；否则作为 `image_ref` 交给引用分支生成文字说明。
    解析失败只记日志，不影响这条消息本身。

    核心生成的引用块只写发送者与正文，模型据此看不出引用的是哪一条消息，
    因此在块尾补一行被引用消息 id，形态与消息自己 `blocks` 末尾的 id 一致；
    引用图有描述时一并补进块内，否则 planner 只能读到 `[Image]` 占位。
    """
    quote = next(
        (component for component in event.get_messages() if isinstance(component, Reply)),
        None,
    )
    if quote is None:
        return

    quote_settings = get_quoted_message_settings(provider_settings)
    quoted_images = await _quoted_image_refs(event, quote, quote_settings)
    captions, unrecognized = await _quoted_image_captions(quoted_images, settings)
    if supports_image:
        request.image_urls.extend(unrecognized)

    try:
        await append_quoted_content(
            event,
            request,
            str(provider_settings.get("default_image_caption_provider_id", "") or ""),
            context,
            quote_settings,
            main_provider_supports_image=supports_image,
            image_ref=unrecognized[0] if unrecognized else None,
        )
    except Exception as e:
        logger.warning(f"[MaiBot] 解析引用消息失败: {e}")
        if captions:
            request.extra_user_content_parts.append(TextPart(text=captions))
        return

    head, tail = QUOTED_MESSAGE_HEAD, QUOTED_MESSAGE_TAIL
    for part in request.extra_user_content_parts:
        if (
            isinstance(part, TextPart)
            and part.text.startswith(head)
            and part.text.endswith(tail)
        ):
            block = part.text[: -len(tail)].replace("[Image]", "[图片]")
            if "[Empty Text]" in block and isinstance(message := event.get_extra("maibot_session_message"), SessionMessage):
                for component in message.raw_message.components:
                    if (isinstance(component, ReplyComponent) and component.target_message_id == str(quote.id)
                            and component.target_message_content and component.target_message_sender_id):
                        block = block.replace("[Empty Text]", component.target_message_content, 1)
                        break
            if captions and "<image_content>" not in block:
                block = f"{block}\n{captions}"
            part.text = f"{block}\n\n{MESSAGE_ID_PREFIX}{quote.id}{tail}"
            break


async def prepare_entry(context, settings, event, entry: dict) -> None:
    """就地填充已入队 entry 的内容，不改变其到达顺序。

    图片的占位替换与描述追加全部由 image_processor 负责，这里只调用它
    拿到最终文本。未配置视觉模型时它只保留 `[图片]` 占位并放行图片，
    图片本身仍会登记进图片表，等模型可用后可直接补算描述。
    """
    try:
        # 保留原始消息链，供核心的文件解析流程使用。
        entry["components"] = list(event.get_messages())
        if roots := event.get_extra("maibot_forward_roots"):
            entry["forward_roots"] = roots

        text, entry["unrecognized_images"] = await process_image_message(
            event, context, settings
        )
        # 语音已由消息入口转成文字，这里用它替换占位正文。判据是「有没有转写
        # 结果」而不是「正文是否为空」：`component_text()` 会把 `Record` 转成
        # `[语音消息]` 占位，正文从此非空，按空串判断的话转写结果永远进不去，
        # 模型看到的就是占位而不是真实内容。
        transcript = event.get_extra("planner_transcript")
        if transcript:
            text = (
                text.replace("[语音消息]", transcript, 1)
                if has_image_components(event)
                else transcript
            )
        if processed_text := event.get_extra("maibot_processed_text"):
            text = processed_text
        if not text or await is_command_message(event, text):
            entry["_skip"] = True
            return
        entry["text"] = text
        if message := entry.get("_session_message"):
            message.processed_plain_text = text
        paths = [path for path, _ in iter_message_image_components(entry["components"])]
        if paths:
            entry["image_paths"] = paths
        hashes = event.get_extra("maibot_image_hashes")
        if hashes and entry.get("message_id"):
            from ...src.maisaka.context.planner_history import planner_history

            entry["image_hashes"] = hashes
            await asyncio.to_thread(
                planner_history, event.unified_msg_origin, anchor=entry["message_id"], images=hashes, paths=paths,
            )
        entry["blocks"] = [
            *await _build_blocks(
                context, event, text, settings, _reply_sees_images(context, event)
            ),
            {"type": "text", "text": f"{MESSAGE_ID_PREFIX}{entry['message_id']}"},
        ]
    except asyncio.CancelledError:
        entry["_skip"] = True
        raise
    except Exception as exc:
        entry["_skip"] = True
        logger.warning(f"[MaiBot] 准备消息失败: {exc}")
    finally:
        entry["_ready"].set()


def extra_blocks_of(entry: dict) -> list[dict]:
    """取出 entry 中除正文块以外的附加 block（system reminder、消息id）。

    返回的是深拷贝：`entry["blocks"]` 与 conversation 历史共享同一份对象
    （见 `save_entries`），把原始引用交给请求侧，下游的就地改写会污染已
    落库的历史。
    """
    prompt = entry.get("text", "")
    extras = []
    prompt_consumed = False
    for block in entry.get("blocks", []):
        if not isinstance(block, dict):
            continue
        if (
            not prompt_consumed
            and block.get("type") == "text"
            and block.get("text") == prompt
        ):
            prompt_consumed = True
            continue
        extras.append(copy.deepcopy(block))
    return extras


def guide_part(guide: str, target_item: dict | None, reminder: str) -> dict:
    """构造挂在消息上的回复提示块，只对本次请求可见。

    `target_item` 是本次回复的目标消息，`None` 表示模型没指定回复对象（`reply`
    未填 `msg_id`）。判定方式对齐上游 `_build_retro_reply_target_block()`：函数
    自己在 `reply_message is None` 时返回空串，「现在{sender}说的…」整段不出现，
    只留对话局面转述。不从调用方传一个布尔标志进来——引用与提示词各自独立
    判一次目标，和上游两处函数各判一次一致。

    `reminder` 是「刚刚已经回过这条消息」的提醒，由调用方在命中重复目标时
    生成。上游把它并进 `reply_requirements`、由 `_build_retro_extra_info_block()`
    包裹后占模板首行，也就是在目标消息块之前；这里同样排在最前面。

    点明发送者、msg_id 与发言内容，避免回复器把别的历史消息当成回复对象；
    正文截断长度与上游 `RETRO_REPLY_TARGET_CONTENT_LIMIT` 一致（300）。走
    render_template 而非 str.format：用户正文可能含花括号。
    """
    target = ""
    if target_item is not None:
        content = str(target_item.get("text") or "").strip()
        if len(content) > 300:
            content = content[:300] + "..."
        target = render_template(
            GUIDE_TARGET_TEXT,
            sender=target_item.get("sender") or "某人",
            message_id=target_item.get("message_id") or "未知",
            content=content or "[无可见文本内容]",
        )
    # 返回 dict 而不是 TextPart 对象:核心把 `req.contexts` 落库时会
    # `json.dumps` 消息内容,对象会抛 "not JSON serializable";而临时块在
    # content 里也靠 dict 键 `_no_save` 才会被 `db/conversation.py` 过滤掉
    # (它用 `isinstance(part, dict)` 判断),对象形态两个目的都达不到。
    return {
        "type": "text",
        "text": render_template(
            GUIDE_TEXT, target=target, reminder=reminder, guide=guide
        ),
        "_no_save": True,
    }
