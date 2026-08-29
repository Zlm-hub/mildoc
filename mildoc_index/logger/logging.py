import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

# 用自定义属性标记本函数是否已初始化，避免依赖 root.handlers 是否为空
# （第三方库如 pymilvus 导入时可能 basicConfig 预置了 StreamHandler，
#   若用 `if not root.handlers` 判断会误判为已配置，导致文件 handler 永不添加）
_LOG_SETUP_FLAG = "_mildoc_index_logging_configured"


def setup_logging(
    name="default",
    level=logging.INFO,
    log_file="mildoc_index.log",
    max_bytes=10 * 1024 * 1024,  # 单个日志文件上限 10MB
    backup_count=3,              # 最多保留 3 个滚动备份（.1/.2/.3）
):
    """配置日志系统：同时输出到控制台和文件。

    日志文件位置：mildoc_index/logs/<log_file>
    采用 RotatingFileHandler，超过 max_bytes 自动轮转，避免单文件无限增长。
    多次调用 setup_logging() 时仅首次真正初始化（幂等），不重复挂 handler。
    """
    log_format = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    formatter = logging.Formatter(log_format)

    # 日志目录：默认 mildoc_index/logs
    log_dir = Path(__file__).resolve().parent.parent / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / log_file

    root = logging.getLogger()

    # 仅首次配置：清掉第三方库可能预置的默认 handler，避免重复控制台输出，
    # 再挂载我们自己的 stream + file handler
    if not getattr(root, _LOG_SETUP_FLAG, False):
        for h in list(root.handlers):
            root.removeHandler(h)
            try:
                h.close()
            except Exception:
                pass

        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(formatter)

        file_handler = RotatingFileHandler(
            log_path,
            encoding="utf-8",
            maxBytes=max_bytes,
            backupCount=backup_count,
        )
        file_handler.setFormatter(formatter)

        root.addHandler(stream_handler)
        root.addHandler(file_handler)
        root.setLevel(level)
        setattr(root, _LOG_SETUP_FLAG, True)

    logger = logging.getLogger(name)
    logger.setLevel(level)
    return logger
