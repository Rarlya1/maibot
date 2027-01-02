"""插件实例级消息、学习与表情扩展点，回调返回 False 可取消当前处理。"""

from collections import defaultdict
from copy import deepcopy
from typing import Any, Awaitable, Callable, DefaultDict, Dict, List, Union

from ..plugin_runtime.host.hook_dispatcher import HookDispatchResult
from ..plugin_runtime.host.hook_spec_registry import HookSpecRegistry


HookListener = Callable[..., Awaitable[Union[bool, Dict[str, Any], None]]]


class FeatureHooks(HookSpecRegistry):
    def __init__(self) -> None:
        super().__init__()
        self.listeners: DefaultDict[str, List[HookListener]] = defaultdict(list)

    async def invoke(self, name: str, **payload: Any) -> bool:
        for callback in tuple(self.listeners.get(name, ())):
            if await callback(**deepcopy(payload)) is False:
                return False
        return True

    async def invoke_hook(self, hook_name: str, **kwargs: Any) -> HookDispatchResult:
        """注册过的命名 Hook 串行传递消息副本；学习等观察回调仍由 invoke 分发。"""
        result = HookDispatchResult(hook_name=hook_name, kwargs=kwargs)
        listeners = tuple(self.listeners.get(hook_name, ()))
        if not listeners:
            return result
        spec = self.get_hook_spec(hook_name)
        if spec is None:
            raise ValueError(f"未注册的消息 Hook：{hook_name}")
        missing = set(spec.parameters_schema["required"]) - kwargs.keys()
        if missing:
            raise ValueError(f"{hook_name} 缺少参数：{sorted(missing)}")
        result.kwargs = deepcopy(kwargs)
        for callback in listeners:
            payload = result.kwargs if spec.allow_kwargs_mutation else deepcopy(kwargs)
            outcome = await callback(**payload)
            if isinstance(outcome, dict) and spec.allow_kwargs_mutation:
                unknown = outcome.keys() - spec.parameters_schema["properties"].keys()
                if unknown:
                    raise ValueError(f"{hook_name} 返回未知参数：{sorted(unknown)}")
                result.kwargs.update(outcome)
            if outcome is False and spec.allow_abort:
                result.aborted = True
                result.stopped_by = repr(callback)
                break
        return result
