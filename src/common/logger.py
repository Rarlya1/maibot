"""日志等级、输出和轮转由 AstrBot 管理。"""

from logging import Logger, LoggerAdapter
from typing import Dict, Optional, Union

from ...astrbot_compat.adapters.logging import raw_logger

binds: Dict[str, LoggerAdapter] = {}


def get_logger(name: Optional[str]) -> Union[Logger, LoggerAdapter]:
    """获取logger实例，支持按名称绑定"""
    if name is None:
        return raw_logger
    logger = binds.get(name)
    if logger is None:
        logger = LoggerAdapter(raw_logger, {"logger_name": name})
        binds[name] = logger
    return logger
