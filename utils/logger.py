# -*- coding: utf-8 -*-
"""统一日志模块 —— 控制台精简 + 文件全量。

使用:
    from utils.logger import init_logger, get_logger

    # 在 pipeline / 实验入口调用一次
    logger = init_logger(save_dir, "bandwidth")

    # 之后任意模块中
    logger = get_logger()
    logger.info("关键节点")     # → 控制台 + 文件
    logger.debug("详细数据")    # → 仅文件
"""

import logging
import sys
import os

_logger = None
_log_file = None


def init_logger(save_dir: str, name: str = "simulation"):
    """初始化日志系统。

    参数:
        save_dir: 日志文件输出目录（同时保存 .log 文件）.
        name:     日志记录器名称.

    返回:
        logging.Logger 实例.
    """
    global _logger, _log_file

    _logger = logging.getLogger(name)
    _logger.setLevel(logging.DEBUG)
    _logger.handlers.clear()

    # 文件处理器：DEBUG 全量
    _log_file = os.path.join(save_dir, f"{name}.log")
    fh = logging.FileHandler(_log_file, encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(logging.Formatter(
        "%(asctime)s [%(levelname)-5s] %(message)s",
        datefmt="%H:%M:%S"))
    _logger.addHandler(fh)

    # 控制台处理器：INFO 及以上
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(logging.Formatter("[%(levelname)s] %(message)s"))
    _logger.addHandler(ch)

    return _logger


def get_logger():
    """获取当前日志记录器（若未初始化，返回默认 root logger）。"""
    return _logger or logging.getLogger("simulation")


def log_file_path():
    """返回日志文件路径。"""
    return _log_file
