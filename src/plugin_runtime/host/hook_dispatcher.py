"""命名 Hook 的实例内分发、调用结果与中止信息。"""

from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, DefaultDict, Dict, List, Optional, Union
import asyncio

from ...common.exceptions import OperationAbortedError
from .hook_spec_registry import HookSpecRegistry


@dataclass(slots=True)
class HookHandlerExecutionResult:
    """单个 HookHandler 的执行结果。

    Attributes:
        handler_name: 完整处理器名称，格式通常为 `plugin_id.component_name`。
        plugin_id: 处理器所属插件 ID。
        success: 本次调用是否成功。
        action: 当前处理器要求的控制动作，仅支持 `continue` 或 `abort`。
        modified_kwargs: 处理器返回的修改后参数字典。
        custom_result: 处理器返回的附加结果。
        error_message: 失败时的错误描述。
    """

    handler_name: str
    plugin_id: str
    success: bool = True
    action: str = "continue"
    modified_kwargs: Optional[Dict[str, Any]] = None
    custom_result: Any = None
    error_message: str = ""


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


class HookAbortedError(OperationAbortedError):
    """将 Hook 中止信息跨业务调用层传递；不代表处理器执行异常。"""

    def __init__(self, result: HookDispatchResult) -> None:
        self.hook_name = result.hook_name
        self.handler_name = result.stopped_by
        self.reason = result.abort_reason
        super().__init__(f"Hook {self.hook_name} 被 {self.handler_name} 中止：{self.reason or '未提供原因'}")

    def to_dict(self) -> Dict[str, Any]:
        """返回可用于工具回执与监控的中止信息。"""
        return {"hook_name": self.hook_name, "handler_name": self.handler_name, "reason": self.reason}


HookListener = Callable[..., Awaitable[Union[bool, Dict[str, Any], HookHandlerExecutionResult, None]]]


class HookDispatcher(HookSpecRegistry):
    """分发当前实例注册的命名 Hook。"""

    def __init__(self) -> None:
        super().__init__()
        self.listeners: DefaultDict[str, List[HookListener]] = defaultdict(list)

    async def invoke_hook(self, hook_name: str, **kwargs: Any) -> HookDispatchResult:
        """串行分发命名 Hook，合并参数和附加结果，遇到中止时停止调用。"""
        hook_name = self._normalize_hook_name(hook_name)
        dispatch_result = HookDispatchResult(hook_name=hook_name, kwargs=kwargs)
        listeners = tuple(self.listeners.get(hook_name, ()))
        if not listeners:
            return dispatch_result
        hook_spec = self.get_hook_spec(hook_name)
        if hook_spec is None:
            raise ValueError(f"未注册的消息 Hook：{hook_name}")
        if not hook_spec.allow_blocking:
            raise ValueError(f"{hook_name} 不允许阻塞处理器")
        schema = hook_spec.parameters_schema
        missing = set(schema.get("required", ())) - kwargs.keys()
        if missing:
            raise ValueError(f"{hook_name} 缺少参数：{sorted(missing)}")
        dispatch_result.kwargs = deepcopy(kwargs)
        for callback in listeners:
            payload = dispatch_result.kwargs if hook_spec.allow_kwargs_mutation else deepcopy(kwargs)
            if hook_spec.default_timeout_ms:
                outcome = await asyncio.wait_for(callback(**payload), hook_spec.default_timeout_ms / 1000)
            else:
                outcome = await callback(**payload)
            if isinstance(outcome, HookHandlerExecutionResult):
                execution_result = outcome
            else:
                execution_result = HookHandlerExecutionResult(
                    handler_name=repr(callback), plugin_id="maibot",
                    action="abort" if outcome is False else "continue",
                    modified_kwargs=outcome if isinstance(outcome, dict) else None,
                )
            if execution_result.custom_result is not None:
                dispatch_result.custom_results.append(execution_result.custom_result)
            if not execution_result.success:
                raise RuntimeError(execution_result.error_message or f"HookHandler {execution_result.handler_name} 执行失败")
            if execution_result.modified_kwargs is not None:
                if hook_spec.allow_kwargs_mutation:
                    if "properties" in schema:
                        unknown = execution_result.modified_kwargs.keys() - schema["properties"].keys()
                        if unknown:
                            raise ValueError(f"{hook_name} 返回未知参数：{sorted(unknown)}")
                    dispatch_result.kwargs.update(execution_result.modified_kwargs)
                else:
                    dispatch_result.errors.append(f"Hook {hook_name} 不允许修改 kwargs")
            if execution_result.action == "abort":
                if not hook_spec.allow_abort:
                    dispatch_result.errors.append(f"Hook {hook_name} 不允许 abort")
                    continue
                dispatch_result.aborted = True
                dispatch_result.stopped_by = execution_result.handler_name
                if isinstance(execution_result.custom_result, dict):
                    reason = execution_result.custom_result.get("reason", "")
                    if isinstance(reason, str):
                        dispatch_result.abort_reason = reason.strip()
                break
        return dispatch_result
