"""插件实例级学习与表情扩展点，回调返回 False 可取消当前处理。"""

from collections import defaultdict
from copy import deepcopy
from typing import Any, Awaitable, Callable, DefaultDict, List


class FeatureHooks:
    def __init__(self) -> None:
        self.listeners: DefaultDict[str, List[Callable[..., Awaitable[bool]]]] = defaultdict(list)

    async def invoke(self, name: str, **payload: Any) -> bool:
        for callback in tuple(self.listeners.get(name, ())):
            if await callback(**deepcopy(payload)) is False:
                return False
        return True
