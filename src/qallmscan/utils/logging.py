"""Logging helpers for QA-LLMScan."""

from __future__ import annotations

import logging


def configure_logging(level: str | int = "INFO") -> None:
    """Configure the root logger once for CLI-style entry points."""
    _resolve_logging_level(level)


def get_logger(name: str) -> logging.Logger:
    """Create or retrieve a configured logger."""
    if not logging.getLogger().handlers:
        configure_logging()
    return logging.getLogger(name)


def _resolve_logging_level(level: str | int) -> int:
    """Normalize a logging level input into a standard logging constant."""
    if isinstance(level, int):
        logging.basicConfig(level=level, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
        return level
    normalized = level.upper()
    resolved = getattr(logging, normalized, None)
    if not isinstance(resolved, int):
        raise ValueError(f"Unsupported logging level: {level}")
    logging.basicConfig(level=resolved, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    return resolved
