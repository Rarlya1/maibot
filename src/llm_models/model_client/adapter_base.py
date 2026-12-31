from typing import TypeVar
import asyncio

from ...common.logger import get_logger
from ..exceptions import ReqAbortException

TaskResultT = TypeVar("TaskResultT")
"""异步任务返回值类型变量。"""

logger = get_logger("llm_adapter_base")


async def await_task_with_interrupt(
    task: asyncio.Task[TaskResultT],
    interrupt_flag: asyncio.Event | None,
) -> TaskResultT:
    """在支持外部中断的前提下等待异步任务完成。

    Args:
        task: 待等待的异步任务。
        interrupt_flag: 外部中断标记。

    Returns:
        TaskResultT: 任务执行结果。

    Raises:
        ReqAbortException: 等待期间收到外部中断信号时抛出。
    """
    started_at = asyncio.get_running_loop().time()
    interrupt_task: asyncio.Task[bool] | None = None
    interrupted = False
    try:
        if interrupt_flag is not None:
            if not interrupt_flag.is_set():
                interrupt_task = asyncio.create_task(interrupt_flag.wait())
                await asyncio.wait({task, interrupt_task}, return_when=asyncio.FIRST_COMPLETED)
            # 同时完成时优先中断，避免新消息已到达却仍使用旧请求的结果。
            if interrupt_flag.is_set():
                interrupted = True
                elapsed = asyncio.get_running_loop().time() - started_at
                logger.info(f"LLM 请求检测到中断信号，准备取消底层任务，elapsed={elapsed:.3f}s")
                task.cancel()
                # 流式处理器在清理缓冲区前携带片段抛出中断异常，逐层保留该异常。
                try:
                    await task
                except ReqAbortException:
                    raise
                except asyncio.CancelledError:
                    pass
                except Exception:
                    logger.debug("中断请求清理失败", exc_info=True)
                raise ReqAbortException("请求被外部信号中断")
        return await task
    finally:
        if interrupt_task is not None:
            interrupt_task.cancel()
            try:
                await interrupt_task
            except asyncio.CancelledError:
                pass
        # 调用方协程被 CancelledError（如 asyncio.wait_for 命中 hard_timeout）打断时，
        # 必须把 child task 也取消，否则上游 httpx 请求会继续在后台运行，
        # 占用连接 / token 并使 hard_timeout 形同虚设。
        # cancel 后再 await 让子任务真正完成清理。
        if interrupted or not task.done():
            # 嵌套请求已经在清理时，不重复取消，避免打断响应流的关闭过程。
            if not task.cancelling():
                task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
            except Exception:
                # 子任务清理过程中的异常（httpx 内部、SDK 等）已不影响主流程的取消语义，
                # 但仍以 debug 级别记录，避免编程错误被完全静默。
                logger.debug("await_task_with_interrupt: 取消子任务后清理时抛出异常", exc_info=True)
