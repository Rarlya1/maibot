"""宿主分配的插件日志器和数据目录。"""

from astrbot.api.star import StarTools
from astrbot.core.log import LogManager
from pathlib import Path

PLUGIN_NAME = "maibot"
raw_logger = LogManager.get_plugin_logger(PLUGIN_NAME)


def get_instance_root() -> Path:
    """宿主分配给本插件的数据目录。"""
    return Path(StarTools.get_data_dir(PLUGIN_NAME))
