"""消息入口、媒体处理和聊天学习素材收集。"""

from astrbot.api import logger
from astrbot.api.event import AstrMessageEvent
from astrbot.api.message_components import Plain, Record
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Dict, List
import asyncio
import hashlib
import time
import uuid

from ....astrbot_compat.adapters.media import read_image_bytes
from ....astrbot_compat.core import is_command_message
from ....astrbot_compat.event.message_adapter import compose_message_text
from ....astrbot_compat.event.person_view import message_components, to_session_message
from ....astrbot_compat.utils import expand_forward_components, fill_content
from ...A_memorix.core.image.component_paths import iter_message_image_components
from ...A_memorix.core.utils.summary_identity import observe_identity
from ...common.async_work import run_sync_work
from ...common.data_models.message_component_data_model import EmojiComponent, ImageComponent, ReplyComponent, VoiceComponent
from ...config.config import global_config
from ...learners.jargon_learner import _is_learnable_session_message
from ...learners.learning_text import extract_learning_text
from ...maisaka.context.messages import SessionBackedMessage
from ...maisaka.context.planner_messages import build_planner_user_prefix_from_session_message
from ...maisaka.jargon_context_matcher import is_jargon_reference_text
from ...person_info.person_info import Person
from ...services.message_word_frequency_service import update_high_frequency_terms_from_context_messages
from .message import SessionMessage, get_command_text


class ChatBot:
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

    async def message_process(self, event: AstrMessageEvent) -> None:
        """将 AstrBot 消息链转换为会话消息，保留平台时间与实际到达时间。"""
        message = to_session_message(event)
        message.received_at = self._arrival_of(event) or time.time()
        message.timestamp = datetime.fromtimestamp(float(event.message_obj.timestamp or message.received_at))
        self.memory_scope.session_ids.add(message.session_id)
        # 转发、引用和语音转写都不是发送者的顶层原话。
        learning_text = extract_learning_text(message.raw_message)
        await self._receive_message(event, message, learning_text)

    async def _invoke_message_hook(self, hook_name: str, message: SessionMessage, event: AstrMessageEvent) -> bool:
        """命名 Hook 中止时仅退出 MaiBot，不拦截宿主或其他插件的处理。"""
        if await self.feature_store.hooks.invoke(hook_name, message=message):
            return True
        logger.info(f"消息 {message.message_id} 在 {hook_name} 中止")
        event.set_extra("maibot_receive_aborted", True)
        return False

    async def _receive_message(self, event: AstrMessageEvent, message: SessionMessage, learning_text: str) -> None:
        """预处理、过滤和注册会话；宿主命令分发后由 on_group_message 接力。"""
        session_id = message.session_id
        # 合并转发必须先展开：`get_message_str()` 对转发通常只给出占位（甚至
        # 空串），下面「空消息即丢弃」与屏蔽判断都会因此误判。上游
        # `process_forward_component()` 把节点内容展开成正文，本插件在入口把
        # 展开结果写回消息链，使后续所有同步路径直接可见。
        try:
            await expand_forward_components(event)
        except Exception as e:
            logger.warning(f"[MaiBot] 展开合并转发失败: {e}")

        source_chain = event.get_extra("maibot_source_chain")
        if isinstance(source_chain, list) or self.memory_config["memory_filter_enabled"]:
            message.raw_message.components = message_components(
                source_chain if isinstance(source_chain, list) else event.get_messages(),
                allowed=lambda uid: self.memory_scope.allowed(session_id, uid),
            )
        for component in message.raw_message.components:
            if isinstance(component, ReplyComponent):
                message.reply_to = component.target_message_id
            elif isinstance(component, ImageComponent):
                message.is_picture = True
            elif isinstance(component, EmojiComponent):
                message.is_emoji = True
        if not await self._invoke_message_hook("chat.receive.before_process", message, event):
            return
        is_notice = await self.handle_notice_message(message)

        # 语音消息必须转文字：语音组件转成正文只有 `[语音消息]` 占位，模型的
        # 决策与回复需要真实内容。判据按**组件**而不是正文是否为空——补上占位
        # 后正文不再是空串，若沿用 `not text` 判断，语音转写会整个失效。
        # 上游 `message.process()` 里先做语音转写，随后才用
        # `processed_plain_text` 走 `check_ban_words()`，顺序与此一致。
        voices = [part for part in message.raw_message.components if isinstance(part, VoiceComponent)]
        if voices and global_config.voice.enable_asr:
            records = [part for part in event.get_messages() if isinstance(part, Record)]
            for voice, record in zip(voices, records, strict=False):
                try:
                    path = await record.convert_to_file_path()
                    if path:
                        voice.source_path = Path(path)
                        voice.content = ""
                except Exception:
                    logger.exception("[MaiBot] 读取语音文件失败")

        await message.process(
            host=self, enable_heavy_media_analysis=False,
            enable_voice_transcription=global_config.voice.enable_asr,
        )
        transcript = "\n".join(voice.transcript for voice in voices if voice.transcript)
        if transcript:
            event.set_extra("planner_transcript", transcript)
        text = transcript or (event.get_message_str() or "").strip() or compose_message_text(event)
        if not text and message.is_picture:
            text = message.processed_plain_text
        if not message.processed_plain_text.strip() and not self.memory_config["memory_filter_enabled"]:
            message.processed_plain_text = text
        if not await self._invoke_message_hook("chat.receive.after_process", message, event):
            return

        if global_config.emoji.steal_emoji:
            from astrbot.api.message_components import Image

            for component in event.get_messages():
                if isinstance(component, Image):
                    task = asyncio.create_task(self._save_emoji(component))
                    self._emoji_tasks.add(task)
                    task.add_done_callback(self._emoji_tasks.discard)

        # 屏蔽词与屏蔽正则命中即整条丢弃。判定必须在引用计数、学习素材与
        # 长期记忆之前：上游 `bot.py` 的 `check_ban_words()` / `check_ban_regex()`
        # 位于 `chat_manager.register_message()` 之前，命中直接 return，既不进
        # `_quote_counter`，也不进历史、记忆与学习。表情收集保留在它之前，
        # 因为上游 `message.process()` 同样早于屏蔽判断。
        if self.message_filter.drop_reason(text) or (
            message.processed_plain_text != text and self.message_filter.drop_reason(message.processed_plain_text)
        ):
            event.stop_event()
            return

        # 引用公式要按到达顺序算目标距离，因此每条普通消息都要计数，无论
        # 它后面是否进入判断。机器人自己的消息走发送路径，由发送后钩子补齐，
        # 这里跳过平台回显，避免同一条回复被计两次。
        if self._is_self_message(event):
            # 上游 `_observe_message_debounce()` 与 `_handle_message()` 都按
            # `is_bot_self()` 挡掉自身消息；AstrBot 多数适配器不派发自身消息，
            # 但回显的平台会，因此这里挡下后 `on_group_message` 不会再看到它。
            event.stop_event()
            return

        if not text:
            return
        command_text = get_command_text(message) if text.startswith("@") else text
        if await is_command_message(event, command_text):
            message.is_command = True
            event.set_extra("maibot_receive_aborted", True)
            return

        # 宿主事件结束后无法重取原图。接收侧先落持久化任务，嵌入和写库由后台执行。
        if not is_notice and self.image_memory_enabled and self.memory_scope.allowed(session_id, message.sender_id):
            image_memory_hashes: Dict[str, str] = {}
            await self._write_image_memory(event, image_memory_hashes)
            event.set_extra("maibot_image_memory_hashes", image_memory_hashes)

        message.message_id = message.message_id or uuid.uuid4().hex
        event.set_extra("maibot_session_message", message)
        await self.chat_manager.get_or_create_session(message)
        if is_notice:
            return
        if (
            self.memory_config["memory_store_messages"] and message.processed_plain_text
            and self.memory_scope.allowed(session_id, message.sender_id)
        ):
            await run_sync_work(message.store_message_to_db)

        # 学习名单与黑名单只挡「收集素材」，不挡「使用已学内容」：不希望被学
        # 的人仍应看到机器人正常使用既有表达。
        if learning_text and event.get_sender_id() and self._learning_allowed(event, session_id):
            material = replace(message, processed_plain_text=learning_text)
            self._buffer_learning(session_id, material)

        if (
            global_config.a_memorix.plugin.enabled
            and global_config.memory_tuning.write_on_message
            and len(text) >= global_config.memory_tuning.write_min_chars
            and self.memory_scope.allowed(session_id, event.get_sender_id() or "")
        ):
            if global_config.a_memorix.person_profile.enabled and message.sender_id:
                user = message.message_info.user_info
                group = message.message_info.group_info
                group_id = group.group_id if group else ""
                person = await run_sync_work(
                    Person.register_person, session_id, user.user_id, user.user_nickname, group_id, user.user_cardname,
                )
                async with self.memory_service.use_kernel() as kernel:
                    await run_sync_work(
                        observe_identity, kernel.metadata_store, platform=session_id, user_id=person.user_id,
                        aliases=[person.user_nickname, user.user_cardname or ""], group_id=group_id,
                    )
            if (
                global_config.a_memorix.integration.person_fact_writeback_enabled
                and message.message_id and message.sender_id
                and len(learning_text) >= global_config.memory_tuning.write_min_chars
            ):
                await asyncio.to_thread(
                    self.memory_flow.fact_writeback.evidence_window, session_id, message.message_id, message, learning_text,
                )
                event.set_extra("maibot_fact_text", learning_text)
            message = replace(message, platform=session_id)
            # 被过滤的转发和引用不能经展开后的宿主字符串重新进入摘要。
            message.processed_plain_text = (
                learning_text if isinstance(source_chain, list) or self.memory_config["memory_filter_enabled"] else text
            )
            message.received_at = message.timestamp.timestamp()
            if self.image_memory_enabled:
                message.image_paths = [
                    path for path, _ in iter_message_image_components(event.get_messages())
                ]
            await self.memory_flow.enqueue(message)

    async def _stt_provider(self):
        """取当前使用的语音转文字模型。"""
        try:
            return await self.context.get_using_stt_provider_async()
        except Exception as e:
            logger.warning(f"[MaiBot] 获取语音模型失败: {e}")
            return None

    async def _save_emoji(self, component) -> None:
        try:
            path = await component.convert_to_file_path()
            data = await run_sync_work(Path(path).read_bytes)
            await self.emoji_manager.ensure_emoji_saved(data)
        except Exception as e:
            logger.warning(f"[MaiBot] 缓存表情图片失败: {e}", exc_info=True)

    async def _write_image_memory(self, event: AstrMessageEvent, image_memory_hashes: Dict[str, str]) -> None:
        """把接收侧原图和用户原话一起交给可恢复的图片写回队列。"""
        message_id = str(event.message_obj.message_id or "")
        if not message_id:
            return
        components = {}
        for component_path, component in iter_message_image_components(event.get_messages()):
            try:
                components[component_path] = await read_image_bytes(component)
            except Exception:
                logger.exception(f"[MaiBot] 暂存原图失败: message_id={message_id}, component_path={component_path}")
        if not components:
            return
        # 与上游 `_explicit_user_text()` 一致：只取用户实际发送的文本组件。
        source_chain = event.get_extra("maibot_source_chain")
        user_statement = " ".join(
            component.text.strip() for component in (source_chain if isinstance(source_chain, list) else event.get_messages())
            if isinstance(component, Plain) and component.text.strip()
        )
        await self.image_writeback.enqueue(
            event.unified_msg_origin, message_id, str(event.get_sender_id() or ""),
            float(event.message_obj.timestamp or 0) or None, user_statement, components,
        )
        # 图片资产按原始字节寻址，不能使用接收侧识图压缩后的哈希。
        image_memory_hashes.update({path: hashlib.sha256(data).hexdigest() for path, data in components.items()})

    def _learning_allowed(self, event, session_id: str) -> bool:
        """这条消息能否进入学习素材。

        名单里「学习」为假、或发送者在黑名单里，都不收集。判断放在入口而不是
        学习任务里：素材一旦进了缓冲区就会被下一次学习整批消费，事后过滤
        既做不到也会让阈值计算失真。
        """
        if not (
            self.learning_scope.learn_enabled("expression", session_id)
            or self.learning_scope.learn_enabled("jargon", session_id)
        ):
            return False
        return not self.learning_scope.blacklisted(
            session_id, event.get_sender_id() or ""
        )

    def _buffer_learning(self, session_id: str, message: SessionMessage) -> None:
        """把一条素材按会话分别放进表达与黑话的缓冲区。

        两段判断互相独立：只开了黑话学习时只有黑话入队，因此表达缓冲区为空
        不会拖住黑话。触发条件按「各自是否够料」判断，见 `_schedule_learning()`。
        """
        if message.session_id != session_id or message.is_notify:
            return
        body = extract_learning_text(message.raw_message)
        if not body:
            return
        expression = global_config.expression.expression_learn_enabled and self.learning_scope.learn_enabled(
            "expression", session_id
        )
        jargon = global_config.jargon.learn_enabled and self.learning_scope.learn_enabled("jargon", session_id)
        if expression:
            self._expression_buffer[session_id].extend([message])
        if (expression or jargon) and _is_learnable_session_message(message):
            if jargon and not is_jargon_reference_text(body):
                self._jargon_buffer[session_id].extend([message])
            self._frequency_buffer[session_id].extend([message])
        self._schedule_learning(session_id)

    def _schedule_learning(self, session_id: str) -> None:
        """任一类素材攒够自己的阈值就起一次学习任务，已在跑则跳过。"""
        ready = (
            global_config.expression.expression_learn_enabled
            and self.learning_scope.learn_enabled("expression", session_id)
            and len(self._expression_buffer[session_id])
            >= global_config.expression.min_messages
        ) or (
            global_config.jargon.learn_enabled
            and self.learning_scope.learn_enabled("jargon", session_id)
            and len(self._jargon_buffer[session_id])
            >= global_config.jargon.min_messages
        )
        if not ready:
            return
        task = self._learn_tasks.get(session_id)
        if task is None or task.done():
            self._learn_tasks[session_id] = asyncio.create_task(
                self._run_learning(session_id)
            )

    async def _run_learning(self, session_id: str) -> None:
        """在并发上限内跑一次学习。

        缓冲区在拿到信号量之后才读取：排队期间可能又攒了更多素材，先读会让
        刚到达的消息留到下一轮，而这一轮已经消费掉了阈值。

        按「各自的阈值」分别消费素材，而不是取一个共同阈值。

        上游 `ExpressionLearner` 与 `JargonLearner` 的 `min_messages_for_extraction`
        都是 10，但两边是**独立**的缓冲区，各自攒够 10 条就各自学。插件原先只
        维护一个共享缓冲区，并且用两边阈值的**最大值**当触发条件，学完又用
        「已消费条数」整体切掉前缀，于是：

        - 表达阈值调高到 30、黑话留 10 时，黑话必须等到 30 条才动，跟它自己
          的配置无关；
        - 一次学习把 30 条全切走，黑话那句「够 10 条就学」永远轮不到中间的
          10 条，只能等下一批 30 条。

        现在每类素材单独入队、单独判断、单独切自己那一段，两边互不影响；
        同一次触发里先表达后黑话，与上游两个 learner 的调用顺序一致。
        """
        async with self._learn_semaphore:
            expression_buffer = self._expression_buffer[session_id]
            jargon_buffer = self._jargon_buffer[session_id]
            frequency_buffer = self._frequency_buffer[session_id]
            batch = frequency_buffer.snapshot()
            if batch:
                try:
                    # 原始消息来自转发、引用和图片展开前的入站快照。
                    context_messages = [
                        SessionBackedMessage.from_session_message(
                            message, raw_message=message.raw_message, visible_text=message.processed_plain_text,
                        )
                        for message in batch if message.session_id == session_id
                    ]
                    await run_sync_work(
                        update_high_frequency_terms_from_context_messages, self.feature_store, context_messages,
                    )
                    frequency_buffer.discard(batch)
                except Exception:
                    logger.exception(f"[MaiBot] 高频词学习失败 | {session_id}")
            try:
                if (
                    global_config.expression.expression_learn_enabled
                    and self.learning_scope.learn_enabled("expression", session_id)
                    and len(expression_buffer) >= global_config.expression.min_messages
                ):
                    messages = expression_buffer.snapshot()
                    expression_buffer.discard(messages)
                    expression_report = await self.expression_learner.learn(
                        session_id,
                        messages,
                        reflect=global_config.expression.expression_self_reflect,
                    )
                    # 上游 `表达学习完成 候选=… 写入=…` 两个数并列，差值就是被拦下
                    # 的量。这里补上各环节的拆分，否则「什么也没学」与「全被拦下」
                    # 在日志里长得一样。超限整批判丢时单独标出：此时候选数与过滤数
                    # 都是 0，不加这一项会被当成模型没答。
                    logger.info(
                        f"[MaiBot] 表达学习: 候选 {expression_report.parsed} 条"
                        f"，过滤后 {expression_report.passed} 条"
                        f"，写入 {expression_report.written} 条"
                        f"（新增 {expression_report.new}）"
                        f"，评估未通过 {expression_report.rejected} 条"
                        f"{'，超单批上限整批丢弃' if expression_report.over_limit else ''}"
                        f" | {session_id}"
                    )
            except Exception:
                logger.exception(f"[MaiBot] 表达学习失败 | {session_id}")
            try:
                if (
                    global_config.jargon.learn_enabled
                    and self.learning_scope.learn_enabled("jargon", session_id)
                    and len(jargon_buffer) >= global_config.jargon.min_messages
                ):
                    messages = jargon_buffer.snapshot()
                    jargon_buffer.discard(messages)
                    jargon_report = await self.jargon_learner.learn(session_id, messages)
                    # 对齐上游 `_log_jargon_update_process()`：parsed / accepted /
                    # skipped / saved / updated 五项分列。
                    logger.info(
                        f"[MaiBot] 黑话学习: 解析 {jargon_report.parsed} 条"
                        f"，候选 {jargon_report.accepted} 条"
                        f"，新增 {jargon_report.saved} 条"
                        f"，更新 {jargon_report.updated} 条"
                        f"，人工词条跳过 {jargon_report.manual_skipped} 条 | {session_id}"
                    )
            except Exception:
                logger.exception(f"[MaiBot] 黑话学习失败 | {session_id}")
        # 学习期间新到的素材仍达标时接着跑一轮，不用等下一条消息来触发。
        self._learn_tasks.pop(session_id, None)
        self._schedule_learning(session_id)

    @staticmethod
    def _is_self_message(event) -> bool:
        """判断消息是否来自机器人自己。

        AstrBot 会把机器人自己发出的消息也派发进来，上游用
        `is_bot_self(platform, user_id)` 挡掉；这里按事件里的机器人账号比对。
        """
        try:
            self_id = str(event.get_self_id() or "")
            sender_id = str(event.get_sender_id() or "")
        except Exception:
            return False
        return bool(self_id) and self_id == sender_id

    @staticmethod
    def _arrival_of(event) -> float | None:
        """消息到达当前进程的墙钟时刻，供防抖按到达时刻计时。

        事件创建时刻与 `time.time()` 同源；拿不到时返回 None，由防抖退化为
        按处理时刻计时。
        """
        created = getattr(event, "created_at", None)
        try:
            return float(created) if created else None
        except (TypeError, ValueError):
            return None

    def _new_entry(self, event: AstrMessageEvent) -> dict:
        """构造入口 entry。"""
        message = event.get_extra("maibot_session_message")
        if isinstance(message, SessionMessage):
            # Planner 按平台消息时间排列上下文，接收时刻只用于防抖与入站记录。
            message = replace(message, received_at=message.timestamp.timestamp())
        else:
            message = to_session_message(event)
            message.received_at = float(event.message_obj.timestamp)
            message.processed_plain_text = event.get_message_str().strip()
        if not message.message_id:
            message.message_id = str(uuid.uuid4())
        message.message_info.additional_config.update({
            "at_bot": event.is_at_or_wake_command,
            "is_mentioned": self._replied_me(event),
        })
        return {
            "_session_message": message,
            "is_notify": message.is_notify,
            "message_id": message.message_id,
            "planner_prefix": build_planner_user_prefix_from_session_message(message),
            "sender": message.message_info.user_info.user_nickname or "某人",
            "_fact_text": event.get_extra("maibot_fact_text"),
            "image_memory_hashes": event.get_extra("maibot_image_memory_hashes"),
            # `reply` 的 `attach_at` 要按 `msg_id` 回查发送者，上游读的是
            # `target_message.message_info.user_info.user_id`。
            "sender_id": message.sender_id,
            "text": "",
            "blocks": [],
            "components": [],
            "sequence": self.runtime_of(event.unified_msg_origin).next_sequence(),
            "_ready": asyncio.Event(),
            "_skip": False,
        }

    def _replied_me(self, event: AstrMessageEvent) -> bool:
        """这条消息是否在回复机器人自己。

        对齐上游 `detect_text_mention()` 第 6 步：那边认 `[回复 xxx(你)：` 与
        `[回复 xxx(<bot_id>)：` 两种文本标记，命中即算提及。AstrBot 不会把回复
        渲染成这种文本，而是给出结构化的 `Reply` 组件，携带 `sender_id` 与
        `chain`，因此这里直接比发送者，判据更强也更准。

        `sender_id` 为 0 或空是该字段的缺省值（部分适配器不填），此时从
        `chain` 里的首条消息取发送者；两者都取不到就按「不是回复我」处理，
        宁可漏一次强制回复，也不把所有回复都当成在回机器人。
        """
        from astrbot.api.message_components import Reply

        quote = next(
            (
                component
                for component in event.get_messages()
                if isinstance(component, Reply)
            ),
            None,
        )
        if quote is None:
            return False
        self_id = str(event.get_self_id() or "").strip()
        if not self_id:
            return False
        sender_id = str(getattr(quote, "sender_id", "") or "").strip()
        if sender_id and sender_id != "0":
            return sender_id == self_id
        for component in quote.chain or []:
            sender = getattr(component, "sender_id", None)
            if sender is not None:
                return str(sender).strip() == self_id
        return False

    async def _fill_image_blocks(self, session_id: str, entries: List[dict], cid: str) -> None:
        """等后台识图完成，按入站消息编号回填文字，不将图像字节写进历史。"""
        for item in entries:
            if not item.get("unrecognized_images"):
                continue
            hashes = dict.fromkeys(digest for digest in item.get("image_hashes", []) if digest)
            descriptions = await asyncio.gather(*(self.image_manager.await_description(digest) for digest in hashes))
            blocks = [{"type": "text", "text": f"<image_content>{text}</image_content>"}
                      for text in descriptions if text]
            if blocks:
                await fill_content(self.context.conversation_manager, session_id, item["message_id"], blocks, cid=cid)
