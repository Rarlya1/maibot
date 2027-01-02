"""接收宿主事件、管理聊天会话、准备消息组件与发送回执。"""

from .chat_manager import BotChatSession, ChatManager

__all__ = ["BotChatSession", "ChatManager"]
