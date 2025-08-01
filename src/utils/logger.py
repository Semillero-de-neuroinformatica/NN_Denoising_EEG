import logging
import os
from logging.handlers import RotatingFileHandler
from pathlib import Path
import sys


def get_logger(
    name: str, log_dir: str = "logs/", level: int = logging.INFO
) -> logging.Logger:
    """
    Configure a logger with:
    - Standard format
    - Console output
    - Rotating file to avoid too large logs

    Args:
        name (str): Logger name
        log_dir (str): Directory where logs will be saved
        level (int): Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)

    Returns:
        logging.Logger: Configured logger
    """

    logger = logging.getLogger(name)
    logger.setLevel(level)

    if logger.hasHandlers():
        return logger

    formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    Path(log_dir).mkdir(parents=True, exist_ok=True)

    file_handler = RotatingFileHandler(
        os.path.join(
            log_dir,
            f"{name}.log"
        ),
        maxBytes=5 * 1024 * 1024,
        backupCount=3
    )
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    return logger
