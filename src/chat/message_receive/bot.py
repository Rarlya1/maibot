from astrbot.api.event import AstrMessageEvent
from astrbot.core.star.filter.command import CommandFilter
from dataclasses import replace
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple
import time
import uuid

from ....astrbot_compat.core.commands import is_command_message
from ....astrbot_compat.event.person_view import to_session_message
from ...common.async_work import run_sync_work
from ...common.data_models.message_component_data_model import AtComponent, MessageSequence, TextComponent
from ...common.logger import get_logger
from ...config.config import global_config
from ...plugin_runtime.component_query import CommandMatch
from ...plugin_runtime.hook_schema_utils import build_object_schema
from ...plugin_runtime.host.hook_dispatcher import HookAbortedError, HookDispatchResult
from ...plugin_runtime.host.hook_spec_registry import HookSpec, HookSpecRegistry
from ...services.chat_migration_gate import chat_migration_gate
from .image_receive_compressor import process_received_images_in_message
from .message import SessionMessage, get_command_text

logger = get_logger("chat_bot")


def is_command_target_allowed(message: SessionMessage) -> bool:
    """含 @ 的命令须指向当前接收账号；无 @ 时正常匹配。"""
    mentions = [component for component in message.raw_message.components if isinstance(component, AtComponent)]
    # 只检查本条消息的结构化提及，不将文本 @、引用或转发内容视为命令接收对象。
    return not mentions or any(component.target_user_id == message.account_id for component in mentions)


def register_chat_hook_specs(registry: HookSpecRegistry) -> List[HookSpec]:
    """注册聊天消息主链内置 Hook 规格。

    Args:
        registry: 目标 Hook 规格注册中心。

    Returns:
        List[HookSpec]: 实际注册的 Hook 规格列表。
    """

    return registry.register_hook_specs(
        [
            HookSpec(
                name="chat.receive.before_process",
                description="在入站消息执行 `SessionMessage.process()` 之前触发，可拦截或改写消息。",
                parameters_schema=build_object_schema(
                    {
                        "message": {
                            "type": "object",
                            "description": "当前入站消息的 SessionMessage。",
                        },
                    },
                    required=["message"],
                ),
                default_timeout_ms=0,
                allow_abort=True,
                allow_kwargs_mutation=True,
            ),
            HookSpec(
                name="chat.receive.after_process",
                description="在入站消息完成轻量预处理后触发，可改写文本、消息体或中止后续链路。",
                parameters_schema=build_object_schema(
                    {
                        "message": {
                            "type": "object",
                            "description": "已完成 `process()` 的 SessionMessage。",
                        },
                    },
                    required=["message"],
                ),
                default_timeout_ms=0,
                allow_abort=True,
                allow_kwargs_mutation=True,
            ),
            HookSpec(
                name="chat.command.before_execute",
                description="在命令匹配成功、实际执行前触发，可拦截命令或改写命令上下文。",
                parameters_schema=build_object_schema(
                    {
                        "message": {
                            "type": "object",
                            "description": "当前命令消息的 SessionMessage。",
                        },
                        "command_name": {
                            "type": "string",
                            "description": "命中的命令名称。",
                        },
                        "plugin_id": {
                            "type": "string",
                            "description": "命令所属插件 ID。",
                        },
                        "matched_groups": {
                            "type": "object",
                            "description": "命令正则命名捕获结果。",
                        },
                    },
                    required=["message", "command_name", "plugin_id", "matched_groups"],
                ),
                default_timeout_ms=0,
                allow_abort=True,
                allow_kwargs_mutation=True,
            ),
            HookSpec(
                name="chat.command.after_execute",
                description="在命令执行结束后触发，可调整返回文本和是否继续主链处理。",
                parameters_schema=build_object_schema(
                    {
                        "message": {
                            "type": "object",
                            "description": "当前命令消息的 SessionMessage。",
                        },
                        "command_name": {
                            "type": "string",
                            "description": "命令名称。",
                        },
                        "plugin_id": {
                            "type": "string",
                            "description": "命令所属插件 ID。",
                        },
                        "matched_groups": {
                            "type": "object",
                            "description": "命令正则命名捕获结果。",
                        },
                        "success": {
                            "type": "boolean",
                            "description": "命令执行是否成功。",
                        },
                        "response": {
                            "type": "string",
                            "description": "命令返回文本。",
                        },
                        "intercept_message_level": {
                            "type": "integer",
                            "description": "命令拦截等级。",
                        },
                        "continue_process": {
                            "type": "boolean",
                            "description": "命令执行后是否继续后续消息处理。",
                        },
                    },
                    required=[
                        "message",
                        "command_name",
                        "plugin_id",
                        "matched_groups",
                        "success",
                        "intercept_message_level",
                        "continue_process",
                    ],
                ),
                default_timeout_ms=0,
                allow_abort=False,
                allow_kwargs_mutation=True,
            ),
        ]
    )


class ChatBot:
    """处理聊天入站、Hook、命令分流和聊天流登记。"""

    async def _invoke_message_hook(
        self,
        hook_name: str,
        message: SessionMessage,
        **kwargs: Any,
    ) -> Tuple[HookDispatchResult, SessionMessage]:
        """触发携带会话消息的命名 Hook。

        Args:
            hook_name: 目标 Hook 名称。
            message: 当前会话消息。
            **kwargs: 需要附带传递的额外参数。

        Returns:
            Tuple[HookDispatchResult, SessionMessage]: Hook 聚合结果以及可能被改写后的消息对象。
        """

        received_at = message.received_at
        hook_result = await self.feature_store.hooks.invoke_hook(
            hook_name,
            message=message,
            **kwargs,
        )
        # Hook 可以修改消息内容，但主程序的接收时刻始终沿用入口记录。
        # 路由和作者来自 AstrBot，不随内容副本跨会话转移。
        mutated_message = hook_result.kwargs["message"]
        if mutated_message is not message:
            mutated_message = replace(
                message, raw_message=mutated_message.raw_message,
                processed_plain_text=mutated_message.processed_plain_text,
                reply_to=mutated_message.reply_to, force_reply=mutated_message.force_reply,
                is_at=mutated_message.is_at, is_mentioned=mutated_message.is_mentioned,
                message_info=replace(message.message_info, additional_config=mutated_message.message_info.additional_config),
            )
            hook_result.kwargs["message"] = mutated_message
        mutated_message.received_at = received_at
        mutated_message.file_source = message.file_source
        return hook_result, mutated_message

    async def _process_commands(
        self, message: SessionMessage, command_result: CommandMatch, event: AstrMessageEvent,
    ) -> Tuple[bool, Optional[str], bool]:
        """分发 MaiBot 实例内匹配的插件命令。

        Args:
            message: 当前待处理的会话消息。
            command_result: 已通过启用状态和会话范围匹配的命令。
            event: 提供宿主授权身份的入站事件。

        Returns:
            Tuple[bool, Optional[str], bool]: ``(是否命中命令, 命令响应文本, 是否继续后续处理)``。
        """
        command_executor, matched_groups, command_info = command_result
        plugin_name = command_info.plugin_name
        command_name = command_info.name
        if command_info.permission != "everyone" and not event.is_admin():
            self._mark_command_message(message, intercept_message_level=1)
            return True, "没有权限", False

        original_message = message
        message.is_command = True
        before_result, message = await self._invoke_message_hook(
            "chat.command.before_execute",
            message,
            command_name=command_name,
            plugin_id=plugin_name,
            matched_groups=dict(matched_groups),
        )
        if before_result.aborted:
            self._mark_command_message(original_message, intercept_message_level=1)
            logger.info(f"命令 {command_name} 跳过执行：{HookAbortedError(before_result)}")
            return True, None, False

        matched_groups = dict(before_result.kwargs["matched_groups"])
        try:
            # 获取插件配置后调用插件命令执行器。
            success, response, intercept_message_level = await command_executor(
                message=message,
                plugin_config=command_info.plugin_config,
                matched_groups=matched_groups,
            )
            continue_process = not bool(intercept_message_level)
        except Exception as exc:
            logger.exception(f"执行命令时出错: {command_name} - {exc}")
            success = False
            response = str(exc)
            intercept_message_level = 1
            continue_process = False

        after_result, message = await self._invoke_message_hook(
            "chat.command.after_execute",
            message,
            command_name=command_name,
            plugin_id=plugin_name,
            matched_groups=dict(matched_groups),
            success=success,
            response=response,
            intercept_message_level=intercept_message_level,
            continue_process=continue_process,
        )
        after_kwargs = after_result.kwargs
        success = bool(after_kwargs["success"])
        raw_response = after_kwargs["response"]
        response = None if raw_response is None else str(raw_response)
        intercept_message_level = int(after_kwargs["intercept_message_level"])
        continue_process = bool(after_kwargs["continue_process"])
        self._mark_command_message(original_message, intercept_message_level)

        if success:
            logger.info(f"命令执行成功: {command_name} (拦截等级: {intercept_message_level})")
        else:
            logger.warning(f"命令执行失败: {command_name} - {response}")

        return True, response, continue_process

    async def _is_command_candidate(self, message: SessionMessage, event: AstrMessageEvent, text: str) -> bool:
        """判断消息是否会进入内置或插件命令链。"""
        handlers = event.get_extra("activated_handlers")
        if handlers and any(isinstance(f, CommandFilter) for handler in handlers for f in handler.event_filters):
            return True
        command_text = get_command_text(message) if text.startswith("@") else text
        if not command_text:
            return False
        return await is_command_message(event, command_text)

    @staticmethod
    def _mark_command_message(message: SessionMessage, intercept_message_level: int) -> None:
        """标记消息已经被命令链消费。

        Args:
            message: 待标记的会话消息。
            intercept_message_level: 命令设置的拦截级别。
        """

        message.is_command = True
        message.message_info.additional_config["intercept_message_level"] = intercept_message_level

    def _handle_command_processing_result(
        self,
        event: AstrMessageEvent,
        cmd_result: Optional[str],
        continue_process: bool,
    ) -> bool:
        """处理命令链结果并决定是否终止主消息链。

        Args:
            event: 当前命令事件。
            cmd_result: 命令响应文本。
            continue_process: 是否继续后续主链处理。

        Returns:
            bool: ``True`` 表示已经终止后续主链。
        """

        if continue_process:
            return False

        # 原文开关只包含普通消息。已消费的本地命令不进入宿主模型或原文表。
        event.set_extra("maibot_receive_aborted", True)
        event.stop_event()
        logger.debug(f"命令处理完成，跳过后续消息处理，有返回文本: {cmd_result is not None}")
        return True

    async def handle_notice_message(self, message: SessionMessage) -> bool:
        """处理通知类消息（戳一戳、撤回、禁言、入群退群等）。

        宿主适配器已完成通知渲染，仅通过 ``is_notify`` 区分通知与普通发言。

        Args:
            message: 当前通知消息（已由适配器设置 ``is_notify=True``）。

        Returns:
            bool: 当前消息是通知消息时返回 ``True``，否则返回 ``False``。
        """

        if not message.is_notify:
            return False

        additional_config = message.message_info.additional_config
        if not isinstance(additional_config, dict):
            return False

        # 通知消息由适配器完整格式化，
        # 此处仅做类型识别，具体文本由消息正常链路输出，避免重复日志。
        return True

    async def echo_message_process(
        self, raw_data: Dict[str, Any], *, message: SessionMessage, event: AstrMessageEvent, storage_message: bool = True,
    ) -> None:
        """处理消息回送 ID 对应关系。

        Args:
            raw_data: 平台适配器上报的原始回送载荷或 AstrBot 单次发送回执。
            message: 本次发送持有的机器人消息，不跨会话按临时 ID 全局查找。
            event: 发送时使用的宿主事件。
            storage_message: 是否允许按原文开关和名单保存这一段。
        """

        if not message.is_bot or message.session_id != event.unified_msg_origin:
            raise ValueError("回执不属于当前会话的出站消息")
        if "content" in raw_data:
            message_data: Dict[str, Any] = raw_data["content"]
            if not message_data:
                return
            message_type = message_data.get("type")
            if message_type != "echo":
                return
            mmc_message_id = message_data.get("echo")
            actual_message_id = message_data.get("actual_id")
        else:
            if not raw_data["success"]:
                return
            mmc_message_id = message.message_id
            actual_message_id = raw_data["message_id"]
        normalized_mmc_message_id = str(mmc_message_id or "").strip()
        normalized_actual_message_id = str(actual_message_id or "").strip()
        if not normalized_mmc_message_id or not normalized_actual_message_id:
            return

        if normalized_mmc_message_id != message.message_id:
            logger.debug(
                f"收到回送消息 ID，但未找到可回填的本地消息: {normalized_mmc_message_id} -> {normalized_actual_message_id}"
            )
            return
        if message.platform_message_id and message.platform_message_id != normalized_actual_message_id:
            raise ValueError("同一出站消息收到不同的平台编号")
        message.platform_message_id = normalized_actual_message_id
        logger.debug(f"收到回送消息ID: {normalized_mmc_message_id} -> {normalized_actual_message_id}")

        # 只在回执确认后插入，未确认的临时 ID 不进引用索引。
        if not storage_message or not self.memory_config["memory_store_messages"]:
            return
        origin = event.get_extra("maibot_session_message")
        if not origin or origin.is_notify or not self.memory_scope.allowed(message.session_id, origin.sender_id):
            return
        texts = [part for part in message.raw_message.components if isinstance(part, TextComponent)]
        body = "".join(part.text for part in texts).strip()
        if body:
            record = replace(message, raw_message=MessageSequence(texts), processed_plain_text=body)
            record.platform_message_id = normalized_actual_message_id
            await run_sync_work(record.store_message_to_db)

    async def message_process(self, event: AstrMessageEvent) -> None:
        """处理宿主适配器整理后的统一消息事件。"""
        received_at = self._arrival_of(event) or time.time()
        message = to_session_message(event)
        message.received_at = received_at
        message.timestamp = datetime.fromtimestamp(float(event.message_obj.timestamp or received_at))
        await self.receive_message(message, event)

    async def receive_message(self, message: SessionMessage, event: AstrMessageEvent) -> None:
        """宿主已在主循环派发。迁移锁仅覆盖接收处理，不跨越防抖与模型请求。"""
        if message.session_id != event.unified_msg_origin:
            raise ValueError("入站消息与 AstrBot 事件的会话不一致")
        await self._receive_with_migration_gate(message, event)

    async def _receive_with_migration_gate(self, message: SessionMessage, event: AstrMessageEvent) -> None:
        """迁移期间等待该聊天流恢复，消息仍由原入站协程持有。"""
        session_id = message.session_id
        async with chat_migration_gate.activity(session_id):
            await self._receive_message(message, event)

    async def _receive_message(self, message: SessionMessage, event: AstrMessageEvent) -> None:
        """处理单条入站会话消息。

        Args:
            message: 待处理的会话消息。
            event: 提供消息链和宿主命令上下文的事件。
        """
        if not message.received_at:
            message.received_at = time.time()
        session_id = message.session_id
        try:
            learning_text = await self.prepare_incoming(event, message)
            image_process_report = process_received_images_in_message(message.raw_message.components)
            if image_process_report.compressed_count or image_process_report.discarded_count:
                image_process_details = []
                if image_process_report.compressed_count:
                    image_process_details.append(
                        f"压缩 {image_process_report.compressed_count} 张，"
                        f"{image_process_report.original_bytes / 1024:.1f}KB -> "
                        f"{image_process_report.compressed_bytes / 1024:.1f}KB"
                    )
                if image_process_report.discarded_count:
                    image_process_details.append(
                        f"丢弃 {image_process_report.discarded_count} 张，"
                        f"{image_process_report.discarded_bytes / 1024:.1f}KB"
                    )
                logger.info(
                    f"消息 {message.message_id} 入站过大图片处理完成: "
                    f"{'；'.join(image_process_details)}"
                )

            original_components = message.raw_message
            before_process_result, message = await self._invoke_message_hook(
                "chat.receive.before_process",
                message,
            )
            if before_process_result.aborted:
                logger.info(f"消息 {message.message_id} 在预处理前中止：{HookAbortedError(before_process_result)}")
                event.set_extra("maibot_receive_aborted", True)
                return

            components_changed = (
                original_components is not message.raw_message and original_components.to_dict() != message.raw_message.to_dict()
            )
            # 通知消息（戳一戳、撤回、禁言等）由适配器标记 is_notify=True。
            is_notice = await self.handle_notice_message(message)
            await self.prepare_voice(event, message)

            # 处理消息内容，识别表情包等二进制数据并转化为文本描述。
            # 如果 Maisaka 需要直接消费图片，会在后续构建 prompt 时按需回填图片二进制数据，
            # 这里不再复制整条原始消息。
            # 入站主链优先保证消息尽快入队，避免图片、表情包、语音分析阻塞适配器超时。
            await message.process(
                host=self,
                enable_heavy_media_analysis=False,
                enable_voice_transcription=global_config.voice.enable_asr,
            )
            host_text = self.incoming_text(event, message)
            rendered_text = message.processed_plain_text
            after_process_result, message = await self._invoke_message_hook(
                "chat.receive.after_process",
                message,
            )
            if after_process_result.aborted:
                logger.info(f"消息 {message.message_id} 在预处理后中止：{HookAbortedError(after_process_result)}")
                event.set_extra("maibot_receive_aborted", True)
                return

            group_info = message.message_info.group_info
            user_info = message.message_info.user_info

            account_id, scope = message.account_id, message.scope
            text = message.processed_plain_text
            if self._is_self_message(event):
                event.stop_event()
                return

            # 已注册命令优先进入命令链；普通消息仍需先通过聊天过滤。
            if await self._is_command_candidate(message, event, host_text):
                # 命令交给 AstrBot 的权限与处理器链，只终止本插件的后续处理。
                self._mark_command_message(message, intercept_message_level=1)
                event.set_extra("maibot_receive_aborted", True)
                return
            effective_text = host_text
            if components_changed or text != rendered_text:
                effective_text = text
                event.set_extra("maibot_processed_text", text)
            if not effective_text.strip():
                event.set_extra("maibot_receive_aborted", True)
                return

            command_result = None
            if (
                self.component_query_service.commands and not is_notice
                and event.is_at_or_wake_command and is_command_target_allowed(message)
            ):
                command_result = self.component_query_service.find_command_by_text(get_command_text(message), session_id)
            if command_result is None:
                for content in dict.fromkeys((host_text.strip(), text.strip())):
                    is_banned, word = self.message_filter.check_ban_words(content)
                    if is_banned:
                        chat_name = group_info.group_name if group_info else "私聊"
                        logger.info(f"[{chat_name}][过滤词识别]消息中含有{word}，filtered")
                        event.stop_event()
                        return
                    is_banned_regex, pattern = self.message_filter.check_ban_regex(content)
                    if is_banned_regex:
                        chat_name = group_info.group_name if group_info else "私聊"
                        logger.info(f"[{chat_name}][正则表达式过滤]消息匹配到{pattern}，filtered")
                        event.stop_event()
                        return

            message.message_id = message.message_id or uuid.uuid4().hex
            chat_manager = self.chat_manager
            await run_sync_work(chat_manager.register_message, message)

            platform = message.platform
            user_id = user_info.user_id
            group_id = group_info.group_id if group_info else None
            _ = await chat_manager.get_or_create_session(
                platform,
                user_id,
                group_id,
                account_id=account_id,
                scope=scope,
                session_id=session_id,
            )  # 确保会话存在

            # 命令处理器内部自行决定是否回复消息，这里只负责流程分发与拦截。
            if command_result is not None:
                is_command, cmd_result, continue_process = await self._process_commands(message, command_result, event)

                # 如果是命令且不需要继续处理，则直接返回，避免落入 HeartFlow / MaiSaka。
                if is_command and self._handle_command_processing_result(event, cmd_result, continue_process):
                    return

            event.set_extra("maibot_session_message", message)
            if not is_notice and not message.is_command:
                await self.collect_features(event, message, effective_text, learning_text)
        except Exception:
            event.set_extra("maibot_receive_aborted", True)
            logger.exception(f"预处理消息失败: {message.message_id}")
            raise
