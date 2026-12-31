"""判断一条消息是不是真正存在的指令。

AstrBot 的指令由 `CommandFilter` 消费，要同时满足两个条件：消息处于唤醒/指令
上下文（`event.is_at_or_wake_command`），且正文命中某个已注册的指令名。插件
这边原先只判「以 `/` 开头」，于是任何 `/随便打的字` 都被当成指令放行——它既
没有对应的 handler，也不会有人回复，却被排除在防抖、学习与记忆之外。

这里补上第二个条件：用 AstrBot 的公开接口 `list_commands()` 取当前生效的
指令名（含别名与子指令的完整签名），只放行真正存在的那些。名字在每次调用时
现算：用户可能随时在面板上改名、启用或禁用指令，缓存会把结果拖旧。

匹配前要剥掉指向机器人的前导 @，对齐上游 `get_command_text()`
（`chat/message_receive/message.py:32-54`）：群聊里「@机器人 /help」的正文由
消息组件拼出来带着 `@名字`，不剥就匹配不上。
"""

import re

from astrbot.api.message_components import ComponentType
from astrbot.core.star.command_management import list_commands


def _command_names(entries) -> set[str]:
    """收集指令的生效名与别名，含子指令。

    子指令的 `effective_command` 已经是「父 子」的完整签名（
    `_compose_command()`），因此扁平收集即可。

    只收真正会被执行的：`enabled=False` 的指令在 pipeline 里被
    `get_handlers_by_event_type()` 跳过，`plugin_activated=False` 的所属插件
    同理，两者都不会有人回应。上游遇到已停用的命令也是「按普通消息处理」
    （`chat/message_receive/bot.py:327-329`），这里保持同一口径。

    逐条判断、不顺带剪枝：子指令是各自的 handler，组被停用不代表子指令也被停用。
    """
    names: set[str] = set()
    for entry in entries:
        if entry.get("enabled") and entry.get("plugin_activated"):
            for value in (
                entry.get("effective_command"),
                *(entry.get("aliases") or []),
            ):
                text = str(value or "").strip()
                if text:
                    names.add(text)
        names |= _command_names(entry.get("sub_commands") or [])
    return names


def _strip_self_mentions(event, body: str) -> str:
    """剥掉消息开头连续若干条指向机器人的 @，与上游 `get_command_text()` 同义。

    只剥「自己」的 @：`@别人 /help` 里那个 @ 是正文的一部分，剥掉会把本不是
    指令的话题误判成指令。渲染形态与 `component_text()` 一致（`@名字`），按名字
    前缀比对；名字取不到时 `component_text()` 用的也是 qq，这里同样兜底。
    """
    self_id = str(event.get_self_id() or "")
    if not self_id or not body.startswith("@"):
        return body

    for component in event.get_messages():
        component_type = getattr(component, "type", None)
        if component_type == ComponentType.Plain:
            # 空白 Plain 是 @ 之间的分隔，不打断剥离。
            if not (getattr(component, "text", "") or "").strip():
                continue
            break
        if component_type != ComponentType.At:
            break
        if str(getattr(component, "qq", "")) != self_id:
            break
        name = getattr(component, "name", "") or getattr(component, "qq", "")
        prefix = f"@{name}"
        if not body.startswith(prefix):
            break
        remainder = body[len(prefix) :]
        if remainder and not remainder[0].isspace():
            break
        body = remainder.lstrip()
    return body


async def is_command_message(event, text: str) -> bool:
    """`text` 是否是一条真正存在的指令。

    唤醒前缀由 AstrBot 的唤醒阶段消费：命中时它把前缀从 `event.message_str`
    上剥掉并置 `is_at_or_wake_command`，所以这里拿到的 `text` 已不含前缀。
    @ 机器人的消息不经过前缀消费，`text` 仍带着 `@名字` 与原来的 `/`。

    首个词去掉前缀后要与某个指令的生效名或别名**整词相等**，不做前缀匹配：
    `/help` 存在不代表 `/helper` 也是指令。指令带参数时（`/reset all`）按
    「指令名 + 空格」开头比对，多词签名（`/指令组 子指令 x`）同样能命中。
    """
    if not event.is_at_or_wake_command:
        return False

    body = re.sub(r"\s+", " ", _strip_self_mentions(event, text.strip()).strip())
    if not body:
        return False

    names = _command_names(await list_commands())
    if not names:
        return False

    candidates = [body] + ([body[1:].strip()] if body.startswith("/") else [])
    return any(
        candidate == name or candidate.startswith(f"{name} ")
        for candidate in candidates
        if candidate
        for name in names
    )
