from __future__ import annotations

import logging
from pathlib import Path

from .config import LOG_LEVELS

logger = logging.getLogger("oncoverse")


def configure_logging(
    level: str = "INFO", log_file: str | Path | None = None, *, experiment_name: str | None = None
) -> logging.Logger:
    normalized_level = level.upper()
    if normalized_level not in LOG_LEVELS:
        supported = ", ".join(sorted(LOG_LEVELS))
        raise ValueError(f"Log level must be one of: {supported}")
    for handler in list(logger.handlers):
        if getattr(handler, "_oncoverse_handler", False):
            logger.removeHandler(handler)
            handler.close()
    logger.setLevel(normalized_level)
    logger.propagate = False
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    console = logging.StreamHandler()
    console._oncoverse_handler = True
    console.setFormatter(formatter)
    logger.addHandler(console)
    if log_file is not None:
        destination = Path(log_file)
        if experiment_name:
            destination = destination / f"{experiment_name}.log"
        destination.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(destination, encoding="utf-8")
        file_handler._oncoverse_handler = True
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    for handler in logger.handlers:
        handler.setLevel(normalized_level)
    return logger


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(f"oncoverse.{name}")
