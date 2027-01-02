"""聊天 Hook 的调用结果与中止信息。"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass(slots=True)
class HookDispatchResult:
    """一次命名 Hook 调用的聚合结果。

    Attributes:
        hook_name: 本次调用的 Hook 名称。
        kwargs: 经阻塞处理器串行处理后的最终参数字典。
        aborted: 是否被某个处理器中止。
        stopped_by: 若被中止，记录触发中止的完整处理器名称。
        abort_reason: 中止处理器通过 custom_result.reason 提供的原因。
        custom_results: 阻塞处理器返回的附加结果列表。
        errors: 本次调用中记录到的错误信息列表。
    """

    hook_name: str
    kwargs: Dict[str, Any] = field(default_factory=dict)
    aborted: bool = False
    stopped_by: Optional[str] = None
    custom_results: List[Any] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    abort_reason: str = ""

    def raise_if_aborted(self) -> None:
        """在需要跨调用层传递中止时使用，由业务边界接收并处理。"""
        if self.aborted:
            raise HookAbortedError(self)


class HookAbortedError(Exception):
    """将 Hook 中止信息跨业务调用层传递；不代表处理器执行异常。"""

    def __init__(self, result: HookDispatchResult) -> None:
        self.hook_name = result.hook_name
        self.handler_name = result.stopped_by
        self.reason = result.abort_reason
        super().__init__(f"Hook {self.hook_name} 被 {self.handler_name} 中止：{self.reason or '未提供原因'}")

    def to_dict(self) -> Dict[str, Any]:
        """返回可用于工具回执与监控的中止信息。"""
        return {"hook_name": self.hook_name, "handler_name": self.handler_name, "reason": self.reason}
