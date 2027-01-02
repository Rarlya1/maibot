"""将 A_memorix 的文本任务交给插件配置的 AstrBot 学习模型。"""

from dataclasses import dataclass
from typing import Dict, List, Optional

from ...src.config.config import global_config
from .memory import get_plugin


@dataclass
class TaskConfig:
    model_list: List[str]
    temperature: Optional[float] = None
    max_tokens: Optional[int] = None
    selection_strategy: str = ""
    hard_timeout: Optional[int] = None


@dataclass
class LLMServiceRequest:
    task_name: str
    request_type: str
    prompt: str
    temperature: Optional[float] = None
    max_tokens: Optional[int] = None
    provider_id: str = ""


@dataclass
class LLMResponseResult:
    response: str


@dataclass
class LLMServiceResult:
    success: bool
    completion: LLMResponseResult
    error: str = ""


def get_available_models() -> Dict[str, TaskConfig]:
    plugin = get_plugin()
    provider = plugin._provider(global_config.provider.learn_provider_id or global_config.provider.planner_provider_id)
    if provider is None:
        return {}
    provider_ids = [provider.meta().id]
    for candidate in plugin.context.get_all_providers():
        provider_id = candidate.meta().id
        if provider_id not in provider_ids:
            provider_ids.append(provider_id)
    task = TaskConfig(model_list=provider_ids)
    return {"memory": task, "utils": task}


class LLMServiceClient:
    def __init__(self, task_name: str, request_type: str) -> None:
        self.task_name = task_name
        self.request_type = request_type

    async def generate_response(self, prompt: str, *, provider_id: str = "", **options) -> LLMResponseResult:
        provider = get_plugin()._provider(
            provider_id or global_config.provider.learn_provider_id or global_config.provider.planner_provider_id
        )
        if provider is None:
            raise RuntimeError(f"{self.request_type} 没有可用的文本模型")
        response = await provider.text_chat(prompt=prompt, **options)
        return LLMResponseResult(response.completion_text.strip())


async def generate(request: LLMServiceRequest) -> LLMServiceResult:
    client = LLMServiceClient(request.task_name, request.request_type)
    options = {"temperature": request.temperature, "max_tokens": request.max_tokens}
    completion = await client.generate_response(
        request.prompt, provider_id=request.provider_id, **{k: v for k, v in options.items() if v is not None}
    )
    if not completion.response:
        return LLMServiceResult(False, completion, f"{request.request_type} 返回空文本")
    return LLMServiceResult(True, completion)
