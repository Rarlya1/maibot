"""插件实例级消息、学习与表情扩展点，回调返回 False 可取消当前处理。"""

from copy import deepcopy
from typing import Any

from ..plugin_runtime.host.hook_dispatcher import HookDispatcher


class FeatureHooks(HookDispatcher):
    async def invoke(self, name: str, **payload: Any) -> bool:
        for callback in tuple(self.listeners.get(name, ())):
            if await callback(**deepcopy(payload)) is False:
                return False
        return True
