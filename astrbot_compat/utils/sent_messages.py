"""回复分段的发送回执；纠正段缺少真实编号时才回查 OneBot 历史。"""

from functools import partial
from types import SimpleNamespace
from typing import Any, Callable, Dict
import asyncio

from astrbot.api import logger
from astrbot.api.event import AstrMessageEvent, MessageChain
from astrbot.api.message_components import Reply
from astrbot.core.utils.quoted_message.onebot_client import OneBotClient

SENT_HISTORY_COUNT = 20
"""回查的最近消息条数。一次回复最多拆成几段，20 条足够覆盖。"""

SENT_HISTORY_TIMEOUT = 5.0
"""回查的超时上限。钩子在发送链路上，不能让一次网络查询把后续处理卡住。"""


def record_send_result(event: AstrMessageEvent, message: MessageChain, response: Any = None) -> Dict[str, Any]:
    """记录调用结果。只有平台返回的出站编号才写进 message_id。"""
    results = event.get_extra().setdefault("planner_send_results", [])
    success = response is not False
    if isinstance(response, dict):
        success = response.get("status") != "failed" and response.get("retcode", 0) in (0, "0")
        data = response.get("data")
        message_id = (data if isinstance(data, dict) else response).get("message_id")
    else:
        message_id = getattr(response, "message_id", None)
    receipt = {
        "index": len(results),
        "segment": message.get_plain_text(with_other_comps_mark=True)[:4000],
        "components": [item.type.value for item in message.chain],
        "set_quote": any(isinstance(item, Reply) for item in message.chain),
        "success": success,
        "message_id": str(message_id).strip() if success and type(message_id) in (int, str) else "",
    }
    results.append(receipt)
    if not success:
        event.set_extra("planner_send_failed", True)
    return receipt


class OneBotReplySender:
    """在单个事件的 send_message 调用内读取 OneBot 返回值，保留宿主序列化和路由。"""

    def __init__(self, event, record_stage: Callable) -> None:
        self.event = event
        self.result = event.get_result()
        self.send_message = event.send_message
        self.record_stage = record_stage

    def detach(self) -> None:
        if self.event.send_message is self:
            self.event.send_message = self.send_message
        self.event.get_extra().pop("planner_onebot_sender", None)

    async def __call__(self, bot, message_chain: MessageChain, **kwargs) -> None:
        if self.event.get_result() is not self.result:
            self.detach()
            return await self.send_message(bot=bot, message_chain=message_chain, **kwargs)

        async def dispatch(send, *args, **params):
            response = await send(*args, **params)
            receipt = record_send_result(self.event, message_chain, response)
            if not receipt["success"]:
                raise RuntimeError("OneBot 拒绝发送消息")
            return response

        # 只把代理交给本次适配器调用，不替换共享的 CQHttp 客户端。
        client = SimpleNamespace(
            send_group_msg=partial(dispatch, bot.send_group_msg),
            send_private_msg=partial(dispatch, bot.send_private_msg),
            send=partial(dispatch, bot.send),
            call_action=partial(dispatch, bot.call_action),
        )
        results = self.event.get_extra().setdefault("planner_send_results", [])
        before = len(results)
        try:
            await self.send_message(bot=client, message_chain=message_chain, **kwargs)
            if len(results) == before:
                raise RuntimeError("OneBot 未发送有效消息组件")
        except Exception:
            if len(results) == before or results[-1]["success"]:
                record_send_result(self.event, message_chain, False)
            # 首段失败时宿主不触发 after_message_sent，须在此保留失败记录。
            if self.event.get_extra("planner_head_message"):
                raise
            self.detach()
            if trace_id := self.event.get_extra("maibot_trace_id"):
                await asyncio.to_thread(
                    self.record_stage, trace_id, self.event.unified_msg_origin, "AstrBot 发送失败",
                    {"text": message_chain.get_plain_text()[:4000], "send_results": list(results),
                     "sent_message_ids": [item["message_id"] for item in results if item["message_id"]]},
                )
            raise


async def find_sent_message_id(event, text: str) -> str:
    """回查最近历史，找出正文包含 `text` 的那条 bot 发言的消息 id。

    倒序遍历（最新的优先）：同一条回复被拆成多段时各段正文不同，命中即那一段。
    比对前去掉全部空白，且用包含而非相等——宿主可能在正文前加了 `reply_prefix`。
    平台不支持 OneBot 历史接口时返回空串（不记日志，那不是异常）。
    """
    target = "".join(str(text or "").split())
    self_id = str(event.get_self_id() or "").strip()
    if not target or not self_id:
        return ""

    group_id = str(event.get_group_id() or "").strip()
    sender_id = str(event.get_sender_id() or "").strip()
    if group_id:
        action, params = "get_group_msg_history", {"group_id": group_id}
    elif sender_id:
        action, params = "get_friend_msg_history", {"user_id": sender_id}
    else:
        return ""

    client = OneBotClient(event)
    try:
        payload = await asyncio.wait_for(
            client.call(action, {**params, "count": SENT_HISTORY_COUNT}),
            timeout=SENT_HISTORY_TIMEOUT,
        )
    except Exception as e:
        logger.warning(f"[MaiBot] 回查已发送消息失败: {e}")
        return ""
    if payload is None:
        return ""

    for message in reversed(payload.get("messages") or []):
        if not isinstance(message, dict):
            continue
        sender = message.get("sender") or {}
        if str(sender.get("user_id") or "") != self_id:
            continue
        content = message.get("message")
        if isinstance(content, list):
            body = "".join(
                str((segment.get("data") or {}).get("text") or "")
                for segment in content
                if isinstance(segment, dict) and segment.get("type") == "text"
            )
        else:
            body = str(content or message.get("raw_message") or "")
        if target in "".join(body.split()):
            message_id = str(message.get("message_id") or "").strip()
            if message_id:
                return message_id

    logger.warning(f"[MaiBot] 回查已发送消息失败，找不到正文匹配的 bot 发言: {text!r}")
    return ""
