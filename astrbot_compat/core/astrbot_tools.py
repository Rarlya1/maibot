"""AstrBot 已注册工具的接入层。

上游 MaiBot 的工具全部由 `src/core/tooling` 统一注册，`maisaka` 只负责取
「本轮可见」的那份；本插件两侧都要接：

- 插件自带的 maibot 工具（`agent_tools.py`），执行逻辑在本插件内；
- AstrBot 侧的工具（插件工具、MCP 工具、执行与文件类工具），执行逻辑在宿主，
  这里只做声明转换与调用转发。

对齐点是「可见性」而非「工具来源」：上游把非内置工具默认放进 deferred，
由 `tool_search` 发现后才出现在后续轮次。AstrBot 的工具数量随插件与 MCP
变化，全量内联进 system prompt 会挤掉上下文，因此同样走 deferred。

执行约定沿用 AstrBot 核心 `FunctionToolExecutor._execute_local()` 的判定顺序：
`handler` 存在时按 `(event, **kwargs)` 调用；否则若子类覆盖了 `call`，按
`(run_context, **kwargs)` 调用；最后才按 `(event, **kwargs)` 调 `run`。三者
都可能产出 `MessageEventResult`、`CallToolResult`、字符串或 `None`，这里把
它们统一压成模型可读的文本。
"""

from astrbot.api import logger
from astrbot.core.agent.tool import FunctionTool, ToolSet
from astrbot.core.astr_agent_runtime.tool_executor import FunctionToolExecutor
from astrbot.core.astr_agent_runtime.tools.computer_tools.shell import ShellSessionTool
from astrbot.core.astr_agent_runtime.tools.cron_tools import FutureTaskTool as FutureTaskTool
from mcp.types import CallToolResult
from typing import Dict, Optional
import asyncio
import base64
import json

from ...src.core.tooling import ToolContentItem, filter_tool_arguments

# 与「对话决策」冲突的那一件：它直接发消息，由主流程负责，planner 调用会造成
# 重复回复或状态竞争。上游把发送与决策分开时同样只有 reply 一条出口。
EXCLUDED_TOOL_NAMES = frozenset({"send_message_to_user"})

# 宿主工具的描述是英文，而上游工具的声明本来就是中文，模型搜索时按中文关键词
# 提问居多（实测 `读取文件` 对英文描述零命中）。这里补一份中文关键词，拼进
# deferred 里的声明描述，让 `tool_search` 的中文查询能命中。
_HOST_TOOL_KEYWORDS: dict[str, str] = {
    "astrbot_execute_shell": "执行命令 执行shell 运行命令 终端 脚本 命令行",
    "astrbot_shell_session": "命令会话 查看长任务 终止进程 后台任务",
    "astrbot_execute_python": "执行python 运行python代码",
    "astrbot_file_read_tool": "读取文件 查看文件 打开文件 读文件",
    "astrbot_file_write_tool": "写文件 写入文件 新建文件 保存文件",
    "astrbot_file_edit_tool": "编辑文件 修改文件 替换文本",
    "astrbot_grep_tool": "搜索文件内容 全文检索 查找关键字",
    "astrbot_upload_file": "上传文件",
    "astrbot_download_file": "下载文件",
    "astrbot_cua_screenshot": "截屏 屏幕截图",
    "astrbot_cua_mouse_click": "鼠标点击",
    "astrbot_cua_keyboard_type": "键盘输入 打字",
}


def available_tools(context, event) -> dict[str, FunctionTool]:
    """取当前会话可用的 AstrBot 工具，按名字索引。

    两个来源合起来才是宿主此刻真正能给模型的全套工具：

    - **注册表**（`llm_tool_manager`）：插件工具、MCP 工具；
    - **运行环境工具**：执行与文件类工具，宿主编译进主 agent 时才装配，
      注册表里没有。

    注册表侧只认 `active` 的工具：那里可能留着被禁用或插件卸载后的残留项，
    放进工具表会让模型调用一个必然失败的入口。

    运行环境侧走宿主同一个入口 `FunctionToolExecutor._get_runtime_computer_tools()`，
    而不是自己按类名拼一份：运行时有 local / sandbox 两套实现，同名工具在两边
    是不同的类（`LocalExecuteShellTool` 与 `ExecuteShellTool`），自己拼一份就要
    跟着宿主改。`main_agent.computer_use.apply_computer_use()` 每次构建主 agent
    都按 `provider_settings.computer_use_runtime` 现造一份直接塞进
    `req.func_tool`，注册表里始终为空——只查注册表会让 planner 看不到 shell、
    python、文件读写与 grep，`tool_search` 无论怎么搜都搜不到。
    """
    tools: dict[str, FunctionTool] = {}
    try:
        tool_set: ToolSet = context.get_llm_tool_manager().get_full_tool_set()
    except Exception as e:
        logger.warning(f"[MaiBot] 展开 AstrBot 工具集失败: {e}")
        tool_set = ToolSet()
    for tool in tool_set.tools:
        name = tool.name.strip()
        if not name or not tool.active:
            continue
        tools[name] = tool

    if event is not None:
        settings = context.get_config(umo=event.unified_msg_origin).get(
            "provider_settings", {}
        )
        runtime = str(settings.get("computer_use_runtime", "none"))
        sandbox = settings.get("sandbox")
        booter = sandbox.get("booter") if isinstance(sandbox, dict) else None
        tools.update(FunctionToolExecutor._get_runtime_computer_tools(runtime, booter))

    return {
        name: tool for name, tool in tools.items() if name not in EXCLUDED_TOOL_NAMES
    }


def specs_of(tools: dict[str, FunctionTool]) -> dict[str, dict]:
    """把工具转成循环用的声明；`parameters` 取深拷贝，避免被下游就地清洗。

    宿主工具的描述是英文，模型按中文提问时 `tool_search` 匹配不到；命中表里的
    工具把中文关键词接在描述后面，只影响检索与给模型看的说明，不改声明本身。
    """
    specs: dict[str, dict] = {}
    for name, tool in tools.items():
        description = str(tool.description or "").strip()
        if keywords := _HOST_TOOL_KEYWORDS.get(name):
            description = f"{description}（{keywords}）"
        specs[name] = {
            "name": name,
            "description": description,
            "parameters": json.loads(json.dumps(tool.parameters or {})),
        }
    return specs


async def execute(
    tool: FunctionTool,
    event,
    args: dict,
    context,
    *,
    call_id: str = "",
    media: Optional[Dict[str, str]] = None,
    content_items: Optional[list[ToolContentItem]] = None,
) -> str:
    """执行一次 AstrBot 工具，返回值压成文本。

    入口按核心 `FunctionToolExecutor._execute_local()` 的判定顺序取：`handler`
    优先，其次覆盖了 `call` 的子类（MCP 工具、权限代理），最后才是 `run`。
    参数按工具的 JSON Schema 过滤：模型偶尔会多带字段，直接
    透传会让严格的 handler 抛 `TypeError`。
    """
    payload = filter_tool_arguments(args, tool.parameters)
    handler = tool.handler
    overrides_call = _overrides_call(tool)
    config = context.get_config(umo=event.unified_msg_origin)
    misc = config.get("agent", {}).get("config", {}).get("misc", {})
    timeout = tool.execution_timeout or misc.get("tool_call_timeout", 120)
    if isinstance(tool, ShellSessionTool) and payload.get("action") in {"poll", "write", "write_line", "interrupt"}:
        yield_time_ms = payload.get("yield_time_ms", 5000)
        if isinstance(yield_time_ms, int) and 0 <= yield_time_ms <= 300000:
            timeout = max(timeout, yield_time_ms / 1000 + 5)
    if handler is not None:
        result = handler(event, **payload)
    elif overrides_call:
        run_context = _context_of(event, context)
        run_context.tool_call_timeout = timeout
        result = tool.call(run_context, **payload)
    elif hasattr(tool, "run"):
        result = tool.run(event, **payload)
    else:
        raise ValueError(f"工具 {tool.name} 没有可执行的入口。")
    try:
        chunks = await asyncio.wait_for(_collect(result), timeout)
    except TimeoutError as exc:
        raise TimeoutError(f"执行超时（{timeout} 秒）") from exc
    text = _render(chunks, event)
    if media is not None and call_id:
        index = 0
        for chunk in chunks:
            content = getattr(chunk, "content", None)
            if not isinstance(content, list):
                continue
            for item in content:
                if getattr(item, "type", None) != "image":
                    continue
                key = f"tool_result:{call_id}:{index}"
                index += 1
                if key in media or len(media) >= 8 or len(item.data) > 8 * 1024 * 1024:
                    continue
                data = base64.b64decode(item.data, validate=True)
                if not data.startswith((b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff", b"GIF87a", b"GIF89a")):
                    continue
                media[key] = "base64://" + item.data
                if content_items is not None:
                    mime_type = str(getattr(item, "mimeType", "") or getattr(item, "mime_type", "") or "").strip()
                    if not mime_type:
                        if data.startswith(b"\x89PNG\r\n\x1a\n"):
                            mime_type = "image/png"
                        elif data.startswith(b"\xff\xd8\xff"):
                            mime_type = "image/jpeg"
                        elif data.startswith((b"GIF87a", b"GIF89a")):
                            mime_type = "image/gif"
                    content_items.append(
                        ToolContentItem(
                            content_type="image",
                            data=item.data,
                            mime_type=mime_type,
                            name=str(getattr(item, "name", "") or "").strip(),
                            metadata={"media_index": key},
                        )
                    )
                text += f"\n可附加图片 media_index={key}"
    return text


def _overrides_call(tool: FunctionTool) -> bool:
    """工具是否自己覆盖了 `call`，与核心的 `is_override_call` 同口径。"""
    for base in type(tool).mro():
        if "call" in base.__dict__ and base.__dict__["call"] is not FunctionTool.call:
            return True
    return False


def _context_of(event, context):
    """给 `call(context, ...)` 形式的工具造一个最小运行上下文。

    只用到 `context.context.event` 与 `context.tool_call_timeout`：前者用于
    权限判定与工具自身的会话解析，后者是 MCP 的读超时。因此按核心
    `AgentContextWrapper` 的同构形态构造，而不是复用核心的 `build_main_agent`
    ——那会连带装配人格、知识与工具集，等于跑第二遍主流程。

    `context` 是插件的星上下文，核心的 `AstrAgentContext.context` 就要它。
    """
    from astrbot.core.astr_agent_context import AgentContextWrapper, AstrAgentContext

    return AgentContextWrapper(context=AstrAgentContext(context=context, event=event))


async def _collect(result) -> list:
    """把同步返回值、协程、异步生成器统一收成结果列表。"""
    if hasattr(result, "__aiter__"):
        return [item async for item in result]
    if hasattr(result, "__await__"):
        return [await result]
    return [result]


def _render(chunks: list, event) -> str:
    """把执行产物压成模型可读的文本。

    与核心 `_execute_local()` 的口径一致：非 `CallToolResult` 的返回值一律
    `str()`；拿到 `None` 意味着工具把消息写进了事件结果，核心会直接把这条
    链发出去。这里只读取、不重复发送——主流程的 `on_decorating_result` 会
    处理其余回复，再发一次就是重复。
    """
    texts: list[str] = []
    delivered = False
    for chunk in chunks:
        if chunk is None:
            delivered = delivered or _has_result_chain(event)
            continue
        structured = getattr(chunk, "structuredContent", None)
        content = getattr(chunk, "content", None)
        if content is not None or structured is not None:
            parts = _content_texts(content) if content else []
            texts.extend(parts)
            if structured is not None:
                data = json.dumps(structured, ensure_ascii=False)
                if data not in parts:
                    texts.append(data)
            continue
        texts.append(str(chunk))
    text = "\n".join(part for part in texts if part)
    if any(isinstance(chunk, CallToolResult) and chunk.isError for chunk in chunks):
        raise RuntimeError(text or "MCP 工具未提供错误详情。")
    if text:
        return text
    if delivered:
        return "工具已执行，消息已写入会话结果。"
    return "工具已执行，没有返回内容。"


def _has_result_chain(event) -> bool:
    """事件结果里是否已经有消息链，与核心的判断同源。"""
    getter = getattr(event, "get_result", None)
    if getter is None:
        return False
    try:
        chain = getattr(getter(), "chain", None)
    except Exception:
        return False
    return bool(chain)


def _content_texts(content) -> list[str]:
    """取 MCP `content` 列表里的文本片段。"""
    if isinstance(content, str):
        return [content]
    texts: list[str] = []
    for item in content:
        text = getattr(item, "text", None)
        if text:
            texts.append(str(text))
    return texts


__all__ = [
    "EXCLUDED_TOOL_NAMES",
    "available_tools",
    "execute",
    "specs_of",
]