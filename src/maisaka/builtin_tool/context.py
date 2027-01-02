"""Maisaka 内置工具执行上下文。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple
import asyncio
import hashlib

from ...common.data_models.message_component_data_model import AtComponent
from ...common.exceptions import OperationAbortedError
from ...common.logger import get_logger
from ...config.config import global_config
from ...core.tooling import ToolExecutionResult
from ...emoji_system.semantic_match import match_emoji_description
from ..context.image_attachment import ContextImage, resolve_context_image
from ..context.message_id_alias import to_display_message_id

if TYPE_CHECKING:
    from ....astrbot_compat.core.planner_tools import PlannerToolRuntime

logger = get_logger("maisaka_builtin_context")


@dataclass
class ResolvedReplyAttachments:
    mentions: List[AtComponent]
    images: List[str]
    emoji: Optional[Tuple[str, str]]


class BuiltinToolRuntimeContext:
    """为拆分后的内置工具提供统一运行时能力。"""

    def __init__(self, runtime: PlannerToolRuntime) -> None:
        self.runtime = runtime
        self.turn = runtime.turn

    @staticmethod
    def build_success_result(
        tool_name: str,
        content: str = "",
        structured_content: Any = None,
        metadata: Optional[Dict[str, Any]] = None,
        post_history_messages: Optional[Sequence[Any]] = None,
    ) -> ToolExecutionResult:
        """构造统一工具成功结果。"""

        return ToolExecutionResult(
            tool_name=tool_name,
            success=True,
            content=content,
            structured_content=structured_content,
            post_history_messages=list(post_history_messages or []),
            metadata=dict(metadata or {}),
        )

    @staticmethod
    def build_failure_result(
        tool_name: str,
        error_message: str,
        structured_content: Any = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> ToolExecutionResult:
        """构造统一工具失败结果。"""

        return ToolExecutionResult(
            tool_name=tool_name,
            success=False,
            error_message=error_message,
            structured_content=structured_content,
            metadata=dict(metadata or {}),
        )

    def _resolve_at_attachment(self, raw_target: Any) -> AtComponent:
        """把 attach_at 参数解析为对目标消息发送者的 at 组件。"""

        if isinstance(raw_target, dict):
            target_user_id = str(raw_target.get("user_id") or "").strip()
            target_message_id = str(raw_target.get("msg_id") or raw_target.get("message_id") or "").strip()
        else:
            target_user_id = ""
            target_message_id = str(raw_target or "").strip()

        if target_user_id:
            return AtComponent(target_user_id=target_user_id)

        target_message_id = self.turn.message_id_aliases.get(target_message_id, target_message_id)
        sender = self.turn.batch_senders.get(target_message_id)
        if sender is None:
            raise ValueError(f"无法解析 at 目标消息：msg_id={to_display_message_id(target_message_id)}")
        return AtComponent(target_user_id=sender[0], target_user_nickname=sender[1])

    async def _resolve_image_attachment(self, raw_attachment: Any) -> str:
        """把 attach_pic 参数按消息或工具媒体索引解析为图片组件。"""

        if isinstance(raw_attachment, dict):
            target_message_id = str(
                raw_attachment.get("media_index")
                or raw_attachment.get("msg_id")
                or raw_attachment.get("message_id")
                or raw_attachment.get("source")
                or ""
            ).strip()
            raw_index = raw_attachment.get("index", raw_attachment.get("image_index", 0))
        else:
            target_message_id = str(raw_attachment or "").strip()
            raw_index = 0

        return await resolve_context_image(self.turn, target_message_id, raw_index)

    async def _resolve_emoji_attachment(self, reference: Any) -> Tuple[str, str]:
        """把 attach_emoji 参数解析为表情包组件。"""

        if isinstance(reference, str):
            return await self.load_emoji_by_description(reference)
        if isinstance(reference, dict):
            if reference.keys() & {"emotion", "content"}:
                if reference.keys() - {"emotion", "content"} or any(
                    not isinstance(value, str) or not value.strip() for value in reference.values()
                ):
                    raise ValueError("语义表情引用只能填写非空的 emotion 和 content 文本。")
                return await self.load_emoji_by_description(
                    reference.get("emotion", ""), content=reference.get("content", ""),
                )
            source_id = reference.get("msg_id")
            index = reference.get("index", 0)
            if reference.keys() - {"msg_id", "index"} or not isinstance(source_id, str) or not source_id.strip():
                raise ValueError("上下文表情引用需要提供 msg_id，可选 index。")
            source_id = source_id.strip()
            source_id = self.turn.message_id_aliases.get(source_id, source_id)
            if source_id not in self.turn.image_hashes:
                raise ValueError("上下文中找不到所引用的表情包消息。")
            return await self.load_context_emoji(self.turn.image_hashes[source_id], index)
        raise ValueError("attach_emoji 需要上下文表情引用、情绪或画面描述。")

    async def load_context_emoji(self, emojis: List[str], index: int) -> Tuple[str, str]:
        """读取上下文中的表情组件，包括尚未注册到可发送表情库的表情。"""
        if type(index) is not int or not 0 <= index < len(emojis) or not emojis[index]:
            raise ValueError("表情图片序号无效或没有可恢复的图片绑定。")
        digest = emojis[index]
        emoji = self.turn.plugin.emoji_manager.store.get_emoji(digest[:32])
        if emoji is None:
            return await ContextImage(binary_hash=digest).load(), ""
        return await self.load_emoji_attachment(emoji, digest)

    async def load_emoji_by_description(self, emotion: str, *, content: str = "") -> Tuple[str, str]:
        emoji = await match_emoji_description(self.turn.plugin.emoji_manager, emotion, content=content)
        return await self.load_emoji_attachment(emoji)

    async def load_emoji_attachment(self, emoji: dict, digest: str = "") -> Tuple[str, str]:
        """按已确定的表情记录加载文件，返回宿主路径与使用计数键。"""
        if emoji["is_banned"]:
            raise ValueError("所选表情包已禁用。")
        path = self.turn.plugin.emoji_manager.path_of(emoji["path"])
        if not path.is_file():
            raise ValueError("表情文件已过期。")
        actual = hashlib.sha256(await asyncio.to_thread(path.read_bytes)).hexdigest()
        if (digest and actual != digest) or actual[:32] != emoji["file_hash"]:
            raise ValueError("表情文件与原消息或登记内容不一致。")
        return str(path), emoji["file_hash"]

    @staticmethod
    def _normalize_attachment_list(raw_value: Any, argument_name: str) -> List[Any]:
        """将可重复附件参数规范化为列表。"""

        if raw_value is None or raw_value == "":
            return []
        if isinstance(raw_value, list):
            return raw_value
        if isinstance(raw_value, (str, dict)):
            return [raw_value]
        raise ValueError(f"{argument_name} 参数类型无效，应为字符串、对象或列表。")

    async def resolve_reply_attachments(
        self, attachments: Optional[Dict[str, Any]],
    ) -> ResolvedReplyAttachments:
        """解析回复附件。图片和 @ 错误由工具返回失败回执，可选表情失败只跳过该表情。"""
        attachment_args = dict(attachments or {})
        raw_emoji = attachment_args.get("attach_emoji")
        # 0 表示不附加表情包，与省略参数一致；其他无效类型仍交给严格校验。
        if type(raw_emoji) is int and raw_emoji == 0:
            raw_emoji = None

        if attachment_args.get("attach_at") and not global_config.chat.enable_reply_at:
            raise ValueError("回复时 @ 用户已关闭，不能使用 attach_at。")
        at_components = [
            self._resolve_at_attachment(raw_target)
            for raw_target in self._normalize_attachment_list(attachment_args.get("attach_at"), "attach_at")
        ]
        image_components = [
            await self._resolve_image_attachment(raw_attachment)
            for raw_attachment in self._normalize_attachment_list(attachment_args.get("attach_pic"), "attach_pic")
        ]
        emoji = None
        if raw_emoji is not None:
            source = {dict: "context", str: "semantic"}.get(type(raw_emoji), "invalid")
            if isinstance(raw_emoji, dict) and raw_emoji.keys() & {"emotion", "content"}:
                source = "semantic"
            try:
                emoji = await self._resolve_emoji_attachment(raw_emoji)
            except OperationAbortedError:
                raise
            except Exception as exc:
                logger.warning(
                    f"attach_emoji resolution=failed source={source} error={type(exc).__name__}", exc_info=True
                )
                self.turn.note(f"表情包解析失败，本次只跳过表情包：{exc}")
            else:
                logger.info(f"attach_emoji resolution=resolved source={source}")

        return ResolvedReplyAttachments(at_components, image_components, emoji)
