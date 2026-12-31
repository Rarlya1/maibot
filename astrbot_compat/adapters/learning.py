"""学习器的多消息请求与 AstrBot Provider 的参数转换。"""

from typing import Awaitable, Callable, Sequence

from ...src.llm_models.payload_content.context_item import ContextItem, get_item_text


async def generate_response_with_context(
    provider: Callable[..., Awaitable[str]], learning_messages: Sequence[ContextItem],
) -> str:
    """首条系统指令和最后一条提取指令单独传递，中间每条素材保留独立的来源编号。"""
    contexts = [{"role": "user", "content": get_item_text(item)} for item in learning_messages[1:-1]]
    return await provider(
        get_item_text(learning_messages[-1]), system_prompt=get_item_text(learning_messages[0]), contexts=contexts,
    )
