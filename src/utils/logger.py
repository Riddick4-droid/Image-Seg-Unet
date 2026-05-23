# src/logger.py
"""
Centralised logging setup for the image-segmentation-unet project.
Usage:
    from src.logger import get_logger
    logger = get_logger(__name__)
"""

import logging
import sys

def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """
    Returns a logger with a consistent format and the specified level.
    If the logger already exists, it reuses it without adding duplicate handlers.

    Args:
        name:  typically __name__ of the calling module
        level: logging level (default INFO)

    Returns:
        logging.Logger
    """
    logger = logging.getLogger(name)
    if not logger.handlers:
        # Create handler only once
        handler = logging.StreamHandler(sys.stdout)
        handler.setLevel(level)
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)

    logger.setLevel(level)
    # Prevent propagation to root logger to avoid duplicate logs
    logger.propagate = False
    return logger