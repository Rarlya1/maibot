"""AstrBot 回复上下文、分段发送和实际出站回执。"""

from astrbot.api import logger
from astrbot.api.event import AstrMessageEvent, MessageChain
from astrbot.core.message.message_event_result import MessageEventResult
from astrbot.core.provider.entities import ProviderRequest
from dataclasses import replace
from pathlib import Path
from typing import List, Optional
import asyncio
import hashlib
import json
import time

from ...src.chat.message_receive.uni_message_sender import plan_chunk_pace
from ...src.chat.utils.utils import calculate_typing_time, process_llm_response_segments_async
from ...src.common.utils.utils_config import ChatConfigUtils
from ...src.config.config import global_config
from ...src.learners.expression_style_utils import (
    is_prompt_example_expression_style,
    normalize_expression_style_for_learning,
)
from ...src.learners.weighted_sampling import weighted_sample
from ...src.maisaka.attention_drift import build_attention_drift_prompt_block
from ...src.maisaka.jargon_context_matcher import extract_jargon_reference_contents
from ...src.maisaka.scenes.factory import get_scene
from ...src.plugins.built_in.chinese_typo.plugin import ReplySegment, apply_typos
from ...src.services.memory_service import MemoryHit
from ..adapters.media import read_image_bytes
from ..utils import (
    PlannerTraceStore,
    append_sent_image_blocks,
    find_sent_message_id,
    mark_sent_reply_quote,
    record_send_result,
)


# 等 bot 自己发出的图片描述就绪的上限。识图由发送时的后台任务构建，正常一轮
# 内完成；超时则只写图片占位，不让等待拖住历史写入。
SENT_IMAGE_DESCRIPTION_TIMEOUT = 30.0


class ReplyEvents:
    async def _inject_reply_context(self, event: AstrMessageEvent, req: ProviderRequest, state: Optional[dict]) -> None:
        session_id = event.unified_msg_origin
        selected = state["selected"] if state else None
        query = selected["text"] if selected else (event.get_message_str() or "").strip()
        blocks: list[str] = []

        # 人格分层：人设由核心注入，行为准则已经随决策侧模板进了 planner 的
        # system prompt（`chat_loop_service._build_request_messages()`），这里
        # 不再重复一次——上游 replyer 的系统提示只有人设、会话注意事项与注意力
        # 漂移三块，`prompts/zh-CN/main/maisaka_replyer.prompt` 里没有
        # `{behavior_style}` 占位符，`_build_request_messages()` 也不拼它。
        # 说话风格同样不在这里：上游把它与本次篇幅要求合并成一句，跟在请求的
        # 最后（`retro_prompt.py` 的 `{reply_style}` 占位符），见 `handover.inject()`。
        # 风格按事件缓存：一次回复可能有多次请求（工具循环），每轮重新抽样
        # 会让同一句话前后风格不一致。
        if not event.get_extra("planner_reply_style"):
            event.set_extra("planner_reply_style", self.persona_styles.pick_style())
        # 会话额外提示词与记忆范围无关，只跟「哪个聊天」有关。
        if extra := ChatConfigUtils.get_chat_prompt_for_chat(
            session_id, not event.is_private_chat()
        ):
            blocks.append("# 本会话要求\n" + extra)
        # 关键词反应：命中后给本次回复追加要求，属于「这条消息怎么回」的指令。
        if reaction := self.message_filter.reaction(query):
            blocks.append(reaction)
        # 漂移风格本体在回复侧也要注入一次，对齐上游 `maisaka_generator_base`
        # 与 `retro_prompt`：planner 那段决定「怎么参与」，这段约束「怎么落笔」，
        # 两处取同一份渲染结果，措辞不会分叉。
        if drift_style := build_attention_drift_prompt_block(
            not event.is_private_chat()
        ):
            blocks.append(drift_style)
        # @ 行为：群聊允许时提示模型可以点名对方，私聊恒不提示。
        if get_scene(not event.is_private_chat()).allow_reply_at:
            blocks.append(
                "# 点名\n"
                "需要对方注意时可以在回复开头 @ 对方；只是接话时不要加 @，"
                "连续几条都带 @ 会显得刻意。"
            )
        batch = state["batch"] if state else []
        references = await self.decider._build_planner_injected_user_messages(
            event,
            batch,
            req.contexts or [],
            selected=selected,
            for_reply=True,
            existing_jargon_contents=extract_jargon_reference_contents(req.system_prompt.split("\n\n")),
        )
        event.set_extra("maibot_reply_references", references)

        if self.learning_scope.use_enabled("expression", session_id) and event.get_extra("planner_expressions") is None:
            # 意图只用于挑选示例，正文仍由宿主生成。工具循环内沿用第一次选择。
            intent = event.get_extra("planner_expression_intent")
            selection_query = query
            if intent:
                selection_query += "\n表达意图：" + json.dumps(intent, ensure_ascii=False)
            expressions = await self._pick_expressions(session_id, selection_query)
            event.set_extra("planner_expressions", expressions)

        if blocks:
            joined = "\n\n".join(blocks)
            # 宿主没配人格时 system_prompt 是空串，别留下前导空行
            req.system_prompt = (
                f"{req.system_prompt}\n\n{joined}" if req.system_prompt else joined
            )

    async def _recall_for_reply(
        self, session_id: str, query: str, extra: Optional[List[MemoryHit]] = None,
    ) -> List[MemoryHit]:
        """正文阶段的常规召回独立检索，排除已经作为聊天印象注入的命中。"""
        result = await self.memory_service.search(
            query, chat_id=session_id, limit=global_config.memory_tuning.inject_top_k
        )
        if not result.success:
            raise RuntimeError(result.error)
        if result.filtered:
            return []
        seen = {hit.hash_value or hit.content for hit in extra or []}
        return [hit for hit in result.hits if (hit.hash_value or hit.content) not in seen]

    async def _pick_expressions(self, session_id: str, query: str) -> List[dict]:
        """按上游快速档或精细档选择本次表达参考。

        对齐 `MaisakaExpressionSelector` 的快速档（`use_vector_expression=false`，
        上游默认值）：

        - 候选池按 `_sample_legacy_expression_candidates()` 构建：count > 1 的
          候选抽一路、全量再抽一路，合并去重，每路至多 5 条；
        - 候选不足 10 条直接跳过。上游 `select_for_reply()` 判
          `len(all_candidates) < 10` 就返回空结果——样本太少时抽出来的「说话
          方式」没有代表性，反而会把个别口癖放大；
        - 权重口径是上游的 `count` 线性映射到 1~5（见 `learners/weighted_sampling.py`），
          对应插件里每次重复学到同一条就加权的 `weight`；
        - 抽样结果按 `features_expression_inject_count` 截断。上游快速档把池子
          整个注入，没有条数配置；插件保留这个上限是为了让「表达占多少上下文
          预算」可控，默认 3 条与上游常见的池子规模相当。

        精细档按向量簇与单条相关性打分，经 MMR 筛选后交给学习模型。
        """
        items = self.feature_store.list_expressions(
            session_id, checked_only=global_config.expression.expression_checked_only
        )
        # 对齐上游 `_load_all_expression_candidates()`：风格归一后为空、或命中
        # 提示词示例泄漏的条目要从候选池里剔掉。上游只在注入侧做这层过滤，
        # 学习侧 `_filter_expressions()` 不管示例风格——老库里已有的示例条目
        # 只能靠这里拦住。
        candidates = []
        for item in items:
            style = normalize_expression_style_for_learning(item.get("style", ""))
            if not item.get("situation") or not style:
                continue
            if is_prompt_example_expression_style(style):
                continue
            candidates.append({**item, "style": style, "count": item.get("weight", 1.0)})
        if len(candidates) < 10 or global_config.expression.inject_count <= 0:
            return []
        if global_config.expression.use_vector_expression:
            provider = self._embedding_provider()
            if provider is None:
                logger.warning("[MaiBot] 表达精细档需要嵌入模型，未选择表达参考")
                return []
            try:
                chosen = await self.expression_learner.select_expressions(
                    session_id, query, candidates, global_config.expression.inject_count,
                )
            except Exception as exc:
                logger.warning(f"[MaiBot] 表达精细档选择失败: {exc}", exc_info=True)
                return []
            if chosen:
                self.feature_store.bump_expression_use([item["id"] for item in chosen])
            return chosen
        frequent = [item for item in candidates if float(item.get("count", 1) or 1) > 1]
        selected_frequent = (
            weighted_sample(frequent, min(len(frequent), 5)) if len(frequent) >= 10 else []
        )
        selected_random = weighted_sample(candidates, min(len(candidates), 5))

        pool: list[dict] = []
        seen: set = set()
        for item in [*selected_frequent, *selected_random]:
            if item["id"] in seen:
                continue
            seen.add(item["id"])
            pool.append(item)
        if not pool:
            return []
        chosen = pool[: global_config.expression.inject_count]
        self.feature_store.bump_expression_use([item["id"] for item in chosen])
        return chosen

    async def _split_reply(self, event: AstrMessageEvent, result: MessageEventResult) -> None:
        from astrbot.api.message_components import At, Plain, Reply

        # 只替换连续的正文，不能跨过图片、引用或 @ 拼接文字。
        indices = [index for index, component in enumerate(result.chain) if isinstance(component, Plain)]
        if not indices:
            return
        start, end = indices[0], indices[-1] + 1
        if end - start != len(indices) or any(not isinstance(item, (At, Reply)) for item in result.chain[:start]):
            return
        text = "".join(component.text for component in result.chain[start:end])
        segments = await process_llm_response_segments_async(text, complete=self._learn_complete)
        chunks = [segment.text for segment in segments]
        if not chunks or chunks == [text]:
            return
        if len(chunks) == 1:
            result.chain[start:end] = [Plain(chunks[0])]
            return

        # 宿主原有的尾部组件跟随最后一段，MaiBot 的独立附件不参与正文拆分。
        tail = result.chain[end:]
        result.chain[start:] = [Plain(chunks[0])]
        event.set_extra("planner_split_rest", chunks[1:])
        event.set_extra("planner_split_tail", tail)

    async def _inject_chinese_typos(self, event: AstrMessageEvent, result: MessageEventResult) -> None:
        from astrbot.api.message_components import Plain

        # 首段是核心要发的那条（未分段时就是整条回复），其余各段在发送后补发。
        head_plains = [
            c for c in result.chain if isinstance(c, Plain) and c.text.strip()
        ]
        rest = list(event.get_extra("planner_split_rest") or [])
        if not head_plains and not rest:
            return

        segments: List[ReplySegment] = [
            {"text": text, "separator": "", "is_correction": False, "quote_previous": False}
            for text in [*(component.text for component in head_plains), *rest]
        ]
        texts: List[str] = []
        corrections: List[dict] = []
        for segment in await asyncio.to_thread(apply_typos, segments, global_config.typo):
            if segment["is_correction"]:
                # 索引与 `on_split_reply_sent` 一致：首段恒为 0，补发各段从 1 起。
                corrections.append({
                    "index": max(0, len(texts) - len(head_plains)),
                    "word": segment["text"],
                    "quote": segment["quote_previous"],
                })
            else:
                texts.append(segment["text"])

        # 首段可能由多个 `Plain` 组成，但它们合成同一条发言，回查时用整条正文。
        head, rest = texts[:len(head_plains)], texts[len(head_plains):]
        for component, text in zip(head_plains, head, strict=True):
            component.text = text
        message_texts = ["".join(head), *rest]
        if rest:
            event.set_extra("planner_split_rest", rest)
        event.set_extra("planner_typo_corrections", corrections)
        event.set_extra("planner_typo_texts", message_texts)

    async def _send_remaining_segments(self, event: AstrMessageEvent, result: Optional[MessageEventResult]) -> None:
        from astrbot.api.message_components import Image, Node, Plain

        runtime = self.runtime_of(event.unified_msg_origin)
        if result is not None and result.is_llm_result() and result.chain and not event.get_extra("planner_head_message"):
            if not event.get_extra("planner_send_results"):
                record_send_result(event, result)
            if not event.get_extra("planner_send_failed"):
                head = runtime.record_sent_message(event, result)
                receipts = event.get_extra("planner_send_results")
                event.set_extra("planner_head_message", head)
                if len(receipts) == 1:
                    await self.echo_message_process(receipts[0], message=head, event=event)

        rest = event.get_extra("planner_split_rest") or []
        tail = event.get_extra("planner_split_tail") or []
        media = event.get_extra("planner_reply_media") or []
        if event.get_extra("planner_send_failed") or not (rest or media or event.get_extra("planner_typo_corrections")):
            return
        # 在第一次等待前取走整批，避免重复回调二次补发。
        event.set_extra("planner_split_rest", [])
        event.set_extra("planner_split_tail", [])
        event.set_extra("planner_reply_media", [])
        # 宿主可在装饰完成后将首段正文渲染为图片或转发节点。
        if result is None or event.get_extra("planner_reply_result", result) is not result or not any(
            isinstance(item, (Image, Node)) or (isinstance(item, Plain) and item.text.strip()) for item in result.chain
        ):
            event.set_extra("planner_typo_corrections", [])
            return

        paces = plan_chunk_pace(rest)
        await self._send_typo_correction(event, 0)
        for index, pace in enumerate(paces, 1):
            chain = [Plain(pace.chunk)]
            if index == len(rest):
                chain.extend(tail)
            if not await runtime.send_reply_item(event, result.derive(chain), pace.delay):
                return
            if index == len(rest) and tail:
                await self._write_sent_image_blocks(event, tail)
            await self._send_typo_correction(event, index)

        sent = []
        try:
            for image, digest in media:
                delay = calculate_typing_time("", is_emoji=digest is not None, is_image=digest is None)
                if not await runtime.send_reply_item(event, result.derive([image]), delay):
                    return
                sent.append(image)
                if digest:
                    self.emoji_manager.update_emoji_usage_by_hash(digest)
        finally:
            # 同批只启动一次历史回写，部分失败也保留已发出的图片及其顺序。
            if sent:
                await self._write_sent_image_blocks(event, sent)

    async def _recognize_sent_image(self, component) -> str:
        """读一张已发送图片的字节并交给 image_manager 后台构建描述。

        机器人自己发出的图片（表情包为主）也要进 `images` 表并拿到描述：这张图
        之后再出现在聊天里（别人转发、被引用）时就能直接命中记录，不必再问一次
        VLM。上游在把发出消息同步进历史后触发同样的后台任务，这里由
        `_writer_of_sent_images()` 登记。

        整个写入任务在后台运行，不阻塞发送链路。`wait_for_build=False` 命中
        缓存时直接返回描述，否则等待同一张图的构建任务。没有描述时返回空串。
        """
        try:
            # `convert_to_file_path()` 会把远程引用落到本地临时文件，返回的就是
            # 宿主缓存的那份路径；`get_image_description()` 要求同时给字节与该路径。
            source_path = Path(await component.convert_to_file_path())
            data = await read_image_bytes(component)
        except Exception as e:
            logger.debug(f"[MaiBot] 读取已发送图片失败: {e}")
            return ""
        if not data:
            return ""
        try:
            description = await self.image_manager.get_image_description(
                image_bytes=data, source_path=source_path, wait_for_build=False
            )
            if description:
                return description
            digest = hashlib.sha256(data).hexdigest()
            return await asyncio.wait_for(
                asyncio.shield(self.image_manager.await_description(digest)),
                timeout=SENT_IMAGE_DESCRIPTION_TIMEOUT,
            )
        except asyncio.TimeoutError:
            logger.warning(f"[MaiBot] 已发送图片识别超时（{SENT_IMAGE_DESCRIPTION_TIMEOUT:g}s）")
        except Exception as e:
            logger.warning(f"[MaiBot] 已发送图片识别失败: {e}")
        return ""

    async def _record_sent_message(self, event: AstrMessageEvent) -> None:
        """首段和补发分段分别计数，学习和记忆只消费一次首段正文。"""
        result = event.get_result()
        message = event.get_extra("planner_head_message")
        if message is None:
            if result is None or event.get_extra("planner_send_failed") or not any(
                getattr(component, "text", "").strip()
                or getattr(component, "file", None)
                or getattr(component, "url", None)
                for component in result.chain
            ):
                return
            message = self.runtime_of(event.unified_msg_origin).record_sent_message(event, result)
        chain = result.chain if result is not None else []
        await self._write_sent_image_blocks(event, chain)
        text = message.processed_plain_text
        if text and self._learning_allowed(event, event.unified_msg_origin):
            self._buffer_learning(event.unified_msg_origin, message)
        if (
            global_config.a_memorix.plugin.enabled
            and global_config.memory_tuning.write_on_message
            and len(text) >= global_config.memory_tuning.write_min_chars
            and self.memory_scope.allowed(event.unified_msg_origin, event.get_sender_id() or "")
        ):
            await self.memory_flow.enqueue(replace(message, platform=event.unified_msg_origin))
        self._mark_reply_sent(event)
        if trace_id := event.get_extra("maibot_trace_id"):
            results = event.get_extra("planner_send_results", [])
            await asyncio.to_thread(
                self._record_host_stage, trace_id, event.unified_msg_origin,
                "AstrBot 部分发送失败" if event.get_extra("planner_send_failed") else "AstrBot 已发送",
                {"text": text[:4000], "components": len(chain), "send_results": results,
                 "sent_message_ids": [item["message_id"] for item in results if item["message_id"]]},
            )
        state = self.handover.state_of(event)
        quoted_target_id = str((state or {}).get("quoted_target_id") or "").strip()
        if state and state["batch"] and global_config.a_memorix.integration.person_fact_writeback_enabled:
            await self.memory_flow.fact_writeback.enqueue(
                session_id=event.unified_msg_origin, group_id=str(event.get_group_id() or ""),
                reply_text=text, batch=state["batch"],
                reply_to=quoted_target_id or state["quote_target_id"] or state["selected_message_id"],
            )
        if quoted_target_id:
            target_item = state["selected"]
            await self._mark_sent_reply_quote(
                event, quoted_target_id, str((target_item or {}).get("text") or "")
            )

        if not state or not result.is_llm_result() or state.get("sent") or event.get_extra("planner_send_failed"):
            return
        state["sent"] = True
        runtime = self.runtime_of(event.unified_msg_origin)
        if state.get("cid"):
            task = asyncio.create_task(runtime.maintain_history(state["batch"], state["cid"]))
            self._followups.add(task)
            task.add_done_callback(self._followups.discard)
        if not state["batch"]:
            request = runtime.followup_request
            if request and request["token"] == event.get_extra("agent_metadata")["maibot_followup"]:
                request["sent"] = True
            return
        runtime.schedule_followup(event, state)

    async def _write_sent_image_blocks(self, event: AstrMessageEvent, chain) -> None:
        """把 bot 自己发出的图片补进历史，与 user 消息同形态。

        核心把这条发言落库成纯文本，图片位整个消失：planner 在后续轮次里既
        看不到 bot 发过图，也看不到图的内容。上游把带 `ImageComponent` 的
        `raw_message` 留在 `_chat_history` 里，planner 读到的是组件的
        `[图片：描述]`。这里等核心提交后补 `[图片]` 和 `<image_content>`，
        没有描述的图片只保留占位符。

        整个过程走后台任务，不阻塞发送链路。
        """
        from astrbot.api.message_components import Image

        images = [component for component in chain or [] if isinstance(component, Image)]
        if not images:
            return
        session_id = event.unified_msg_origin
        writer = asyncio.create_task(
            self._writer_of_sent_images(session_id, images)
        )
        self._image_tasks.add(writer)
        writer.add_done_callback(self._image_tasks.discard)
        writer.add_done_callback(
            lambda finished: self._log_sent_image_write_result(session_id, finished)
        )

    async def _writer_of_sent_images(self, session_id: str, images: list) -> None:
        """等图片描述就绪，按发送顺序把描述或占位写进本会话最后一条 bot 发言。"""
        descriptions = await asyncio.gather(
            *(self._recognize_sent_image(component) for component in images)
        )
        blocks = [
            {"type": "text", "text": f"[图片]\n<image_content>{text}</image_content>" if text else "[图片]"}
            for text in descriptions
        ]
        if not blocks:
            return
        await append_sent_image_blocks(
            self.context.conversation_manager, session_id, blocks
        )

    @staticmethod
    def _log_sent_image_write_result(session_id: str, task: asyncio.Task) -> None:
        """后台任务异常不该静默丢弃，记一条即可。"""
        if task.cancelled():
            return
        try:
            task.result()
        except Exception as e:
            logger.warning(f"[MaiBot] 补写已发送图片失败: {e} session={session_id}")

    async def _send_typo_correction(self, event: AstrMessageEvent, index: int) -> None:
        """补发 `index` 段对应的错别字纠正消息。

        对齐上游 `chinese_typo`：纠正词是紧跟在所属那一段之后的独立消息段。
        `quote` 为真时引用**含错字的那条 bot 发言**，优先使用该段发送回执，
        缺少编号时按正文回查 OneBot 历史接口（`find_sent_message_id()`）；
        查不到就不引用，绝不复用入站消息 id（那会引用到用户那条消息上）。
        纠正段同样遵守当前会话的引用频率。
        """
        corrections = list(event.get_extra("planner_typo_corrections") or [])
        mine = [item for item in corrections if item.get("index") == index]
        if not mine:
            return
        # 取走自己这几条，避免同一事件被重复触发时二次发送。
        event.set_extra(
            "planner_typo_corrections",
            [item for item in corrections if item.get("index") != index],
        )

        from astrbot.api.message_components import Plain, Reply

        texts = list(event.get_extra("planner_typo_texts") or [])
        sent_text = texts[index] if 0 <= index < len(texts) else ""
        # 同一条发言里可能有多处错字（规则模式按段独立抽签），它们引用同一条
        # 发言，因此消息 id 只回查一次。
        sent_id = ""
        runtime = self.runtime_of(event.unified_msg_origin)
        if runtime.scene.quote_frequency != "never" and any(item.get("quote") for item in mine):
            results = event.get_extra("planner_send_results", [])
            if results:
                sent_id = results[-1]["message_id"]
            if not sent_id:
                sent_id = await find_sent_message_id(event, sent_text)
        for correction in mine:
            chain: list = []
            if correction.get("quote") and sent_id:
                chain.append(Reply(id=sent_id))
            word = correction["word"]
            chain.append(Plain(word))
            delay = calculate_typing_time(word)
            if not await runtime.send_reply_item(event, MessageChain(chain), delay):
                return

    async def _mark_sent_reply_quote(
        self, event: AstrMessageEvent, quote_target_id: str, quoted_text: str
    ) -> None:
        """把本次回复引用了哪条消息记进历史。

        上游发送成功后立刻调 `append_sent_message_to_chat_history(...,
        source_kind="guided_reply")`，把带 `Reply` 组件的发言写进 `_chat_history`。
        插件这条发言由核心落库，且核心要等到 turn 结束才提交，因此先等本会话
        空闲，再给刚提交的那条补引用块。
        """
        session_id = event.unified_msg_origin
        try:
            await mark_sent_reply_quote(
                self.context.conversation_manager,
                session_id,
                quote_target_id,
                quoted_text,
            )
        except Exception as e:
            logger.warning(f"[MaiBot] 记录回复引用目标失败: {e}")

    def _mark_reply_sent(self, event: AstrMessageEvent) -> None:
        """回复真正发出后，才记一次群聊回复额度。

        上游 `builtin_tool/reply.py` 在 `if not sent: return failure` 之后调
        `record_planner_reply()`，决策通过但没发出去不计额度。判定口径必须是
        「本事件的回复已由 planner 决定」且「确实有内容发出」：核心对纯 `@`
        唤醒这类没有可识别输入的消息会直接结束事件，`after_message_sent` 不会
        触发，因此这里不会误记。
        """
        if not event.get_extra("planner_should_reply"):
            return
        if event.is_private_chat():
            # 私聊不统计群聊动态门控的回复额度。
            return
        # 流式输出下 respond 阶段按段调用，`after_message_sent` 会随每一段触发。
        # 上游把「一次回复拆成多条消息」也只记一次，这里用事件级标记对齐。
        if event.get_extra("planner_reply_recorded"):
            return
        event.set_extra("planner_reply_recorded", True)
        self.runtime_of(event.unified_msg_origin)._message_turn_scheduler.record_reply()

    def _record_host_stage(self, trace_id: str, session_id: str, stage: str, detail: dict) -> None:
        """向本轮记录追加宿主交接或发送结果，不重新执行模型和工具。"""
        store = PlannerTraceStore(self.data_dir, global_config.debug.maisaka_prompt_preview_limit)
        record = store.read_trace(trace_id)
        if record and record["session_id"] == session_id:
            record.pop("summary", None)
            record.setdefault("host_stages", []).append({"stage": stage, "time": time.time(), **detail})
            store.write_trace(record)
