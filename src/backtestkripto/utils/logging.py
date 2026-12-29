"""Structured logging setup using Rich."""

from __future__ import annotations

import logging

from rich.logging import RichHandler


def configure_logging(level: str = "INFO") -> None:
    """Configure root logger for backtestkripto with Rich formatting."""
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    root = logging.getLogger("backtestkripto")
    root.setLevel(numeric_level)
    if not root.handlers:
        rich_handler = RichHandler(rich_tracebacks=True, show_path=False, markup=False)
        formatter = logging.Formatter("%(message)s", datefmt="[%X]")
        rich_handler.setFormatter(formatter)
        root.addHandler(rich_handler)
    else:
        for existing in root.handlers:
            existing.setLevel(numeric_level)


def get_logger(name: str) -> logging.Logger:
    """Return a child logger under the backtestkripto namespace."""
    return logging.getLogger(f"backtestkripto.{name}")
