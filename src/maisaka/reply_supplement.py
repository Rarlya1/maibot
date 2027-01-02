"""被动回复的目标及附件编排，复用实际 Planner 请求前缀。"""

from dataclasses import dataclass
from pydantic import BaseModel, ConfigDict, Field, model_validator
from typing import Annotated, Any, Dict, Iterable, List, Literal, Optional, Tuple, Union
import asyncio
import json

from ...astrbot_compat.adapters.compaction import ResponseRequest
from ...astrbot_compat.core.planner_tools import PlannerTurn
from ...astrbot_compat.core.tooling import ToolSet
from ..common.exceptions import OperationAbortedError
from ..common.llm_json import validate_llm_json
from ..common.logger import get_logger
from ..common.prompt_i18n import load_prompt
from ..llm_models.payload_content.context_item import ContextItemBuilder, RoleType
from .context.image_attachment import ContextImage
from .context.message_id_alias import to_display_message_id
from .scenes.factory import get_session_scene

logger = get_logger("reply_supplement")


class SupplementNode(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class ReplyNode(SupplementNode):
    type: Literal["reply"]


class AtNode(SupplementNode):
    type: Literal["at"]
    msg_id: str = Field(min_length=1)


class PictureNode(SupplementNode):
    type: Literal["pic"]
    source: str = Field(min_length=1)
    index: int = Field(ge=0)


class EmojiNode(SupplementNode):
    type: Literal["emoji"]
    index: Optional[int] = Field(default=None, ge=0)
    source: Optional[str] = Field(default=None, min_length=1)
    description: Optional[str] = Field(default=None, min_length=1)
    emotion: Optional[str] = Field(default=None, min_length=1)
    content: Optional[str] = Field(default=None, min_length=1)

    @property
    def is_semantic(self) -> bool:
        return any(value is not None for value in (self.description, self.emotion, self.content))

    @model_validator(mode="after")
    def validate_reference(self) -> "EmojiNode":
        if self.is_semantic:
            if self.source is not None or self.index is not None:
                raise ValueError("情绪描述不能与表情来源或编号同时填写。")
            if self.description is not None and (self.emotion is not None or self.content is not None):
                raise ValueError("旧版 description 不能与 emotion 或 content 同时填写。")
            if any(value is not None and not value.strip() for value in (self.description, self.emotion, self.content)):
                raise ValueError("表情语义查询文本不能为空。")
        elif self.source is None or not self.source.strip():
            raise ValueError("上下文表情需要消息来源。")
        return self


class ReplySupplementPlan(SupplementNode):
    """一份发送编排；reply 只能出现一次，不能携带或改写正文。"""

    msg_id: Optional[str] = Field(min_length=1)
    parts: List[Annotated[Union[ReplyNode, AtNode, PictureNode, EmojiNode], Field(discriminator="type")]] = Field(
        min_length=1, max_length=16,
    )

    @model_validator(mode="after")
    def require_one_reply(self) -> "ReplySupplementPlan":
        if sum(isinstance(part, ReplyNode) for part in self.parts) != 1:
            raise ValueError("回复补充编排必须且只能包含一个 reply 占位符")
        return self


@dataclass
class SupplementResources:
    """只允许引用本轮 Planner 已看到的资源，不受生成期间新消息影响。"""

    messages: Dict[str, Optional[Tuple[str, str]]]
    pictures: Dict[str, List[ContextImage]]
    allow_at: bool
    context_emojis: Dict[str, List[str]]

    @classmethod
    def capture(cls, turn: PlannerTurn) -> "SupplementResources":
        messages = {key: turn.batch_senders.get(key) for key in turn.batch_images}
        pictures = {key: list(images) for key, images in turn.batch_images.items() if images}
        for key, reference in turn.tool_media.items():
            pictures[key] = [ContextImage(reference=reference)]
        # 宿主没有独立的表情组件，图片与表情引用共享原消息的图片序号。
        context_emojis = {key: list(hashes) for key, hashes in turn.image_hashes.items() if any(hashes)}
        scene = get_session_scene(turn.session_id)
        return cls(messages, pictures, scene.allow_reply_at, context_emojis)

    @staticmethod
    def resolve_id(value: str, candidates: Iterable[str]) -> str:
        matches = [key for key in candidates if value == key or (
            not key.startswith("tool_result:") and value == to_display_message_id(key)
        )]
        if len(matches) != 1:
            raise ValueError(f"回复补充器引用的资源不存在或编号有歧义：{value}")
        return matches[0]

    def inventory(self) -> Dict[str, Any]:
        pictures = []
        for key, images in self.pictures.items():
            indices = [i for i, image in enumerate(images) if image.reference or image.binary_hash]
            if indices:
                source = key if key.startswith("tool_result:") else to_display_message_id(key)
                pictures.append({"source": source, "indices": indices})
        return {
            "message_ids": [to_display_message_id(key) for key in self.messages],
            "pictures": pictures,
            "context_emojis": [{"source": to_display_message_id(key),
                                "indices": [i for i, digest in enumerate(emojis) if digest]}
                               for key, emojis in self.context_emojis.items()],
            "allow_at": self.allow_at,
        }


@dataclass
class ReplySupplement:
    plan: ReplySupplementPlan
    mentions: List[Tuple[str, str]]
    trailing_mentions: List[Tuple[str, str]]
    # 路径和表情计数键。None 表示普通图片，空字符串表示仅有原图的上下文表情。
    media: List[Tuple[str, Optional[str]]]


async def resolve_supplement(
    plan: ReplySupplementPlan, resources: SupplementResources, turn: PlannerTurn,
) -> ReplySupplement:
    """目标、提及和图片必须取自本轮；表情匹配失败只跳过该表情。"""
    if plan.msg_id is not None:
        plan.msg_id = resources.resolve_id(plan.msg_id, resources.messages)
    result = ReplySupplement(plan, [], [], [])
    body_seen = False
    media_seen = False
    parts: List[Union[ContextImage, EmojiNode]] = []
    for part in plan.parts:
        if isinstance(part, ReplyNode):
            body_seen = True
        elif isinstance(part, AtNode):
            if not resources.allow_at:
                raise ValueError("回复时 @ 用户已关闭")
            if media_seen:
                raise ValueError("@ 必须紧邻正文，不能放在图片或表情之后。")
            mentions = result.trailing_mentions if body_seen else result.mentions
            part.msg_id = resources.resolve_id(part.msg_id, resources.messages)
            sender = resources.messages[part.msg_id]
            if sender is None:
                raise ValueError(f"无法解析 at 目标消息：msg_id={to_display_message_id(part.msg_id)}")
            mentions.append(sender)
        else:
            if not body_seen:
                raise ValueError("图片和表情必须放在 reply 之后。")
            media_seen = True
            if isinstance(part, PictureNode):
                part.source = resources.resolve_id(part.source, resources.pictures)
                images = resources.pictures[part.source]
                if part.index >= len(images):
                    raise ValueError(f"回复补充器图片序号超出范围：{part.source}:{part.index}")
                parts.append(images[part.index])
            else:
                parts.append(part)
    result.media = await _resolve_supplement_attachments(parts, resources, turn)
    return result


async def _resolve_supplement_attachments(
    parts: List[Union[ContextImage, EmojiNode]], resources: SupplementResources, turn: PlannerTurn,
) -> List[Tuple[str, Optional[str]]]:
    components: List[Tuple[str, Optional[str]]] = []
    for part in parts:
        if isinstance(part, ContextImage):
            components.append((await part.load(), None))
        elif isinstance(part, EmojiNode):
            source = "semantic" if part.is_semantic else "context"
            try:
                if part.is_semantic:
                    emoji = await turn.runtime.tool_ctx.load_emoji_by_description(
                        part.emotion or part.description or "", content=part.content or "",
                    )
                else:
                    source_id = resources.resolve_id(part.source or "", resources.context_emojis)
                    emoji = await turn.runtime.tool_ctx.load_context_emoji(
                        resources.context_emojis[source_id], part.index if part.index is not None else 0,
                    )
            except OperationAbortedError:
                raise
            except Exception as exc:
                logger.warning(
                    f"attach_emoji resolution=failed source={source} path=supplement error={type(exc).__name__}",
                    exc_info=True,
                )
                turn.note(f"表情包解析失败，本次只跳过表情包：{exc}")
            else:
                components.append(emoji)
                logger.info(f"attach_emoji resolution=resolved source={source} path=supplement")
    return components


async def generate_reply_supplement(
    snapshot: ResponseRequest, guidance: str, turn: PlannerTurn, tool_set: ToolSet,
) -> ReplySupplement:
    """补充生成失败时携带错误重生成一次，再失败则终止本次回复。"""
    resources = SupplementResources.capture(turn)
    try:
        return await _generate_reply_supplement_once(snapshot, guidance, turn, tool_set, resources)
    except OperationAbortedError:
        raise
    except Exception as exc:
        logger.warning(f"回复补充器生成失败，将重生成一次: session={turn.session_id}", exc_info=True)
        retry_error = f"{type(exc).__name__}: {exc}"
        turn.note(f"回复补充器第 1 次生成失败：{retry_error}")
    return await _generate_reply_supplement_once(snapshot, guidance, turn, tool_set, resources, retry_error=retry_error)


async def _generate_reply_supplement_once(
    snapshot: ResponseRequest, guidance: str, turn: PlannerTurn, tool_set: ToolSet,
    resources: SupplementResources, *, retry_error: str = "",
) -> ReplySupplement:
    """保留 Planner 的模型、工具及消息前缀，只在末尾追加编排任务。"""
    def build_request() -> ResponseRequest:
        request = snapshot.detached_snapshot()
        schema = ReplySupplementPlan.model_json_schema()
        if not resources.allow_at:
            # 在请求声明中移除不可用的 @ 节点，私聊不向模型提供该选项。
            node_schema = schema["properties"]["parts"]["items"]
            at_ref = node_schema["discriminator"]["mapping"].pop("at")
            node_schema["oneOf"] = [node for node in node_schema["oneOf"] if node["$ref"] != at_ref]
            del schema["$defs"]["AtNode"]
        instruction = load_prompt(
            "reply_supplement", guidance=guidance,
            resources=json.dumps(resources.inventory(), ensure_ascii=False),
            schema=json.dumps(schema, ensure_ascii=False),
        )
        request.context_items.append(
            ContextItemBuilder().set_role(RoleType.User).add_text_content(instruction).build()
        )
        if retry_error:
            request.context_items.append(
                ContextItemBuilder().set_role(RoleType.User).add_text_content(
                    load_prompt("reply_supplement_retry", error=retry_error),
                ).build()
            )
        return request

    request = await asyncio.to_thread(build_request)
    result = await request.generate_response_from_snapshot(turn.session_id, tool_set=tool_set)
    if result.usage is not None:
        logger.info(f"回复补充器缓存: session={turn.session_id} {result.usage}")
    if result.tools_call_name:
        raise ValueError("回复补充器不得调用工具")
    plan = validate_llm_json(result.completion_text, ReplySupplementPlan)
    return await resolve_supplement(plan, resources, turn)
