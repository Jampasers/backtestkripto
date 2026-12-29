"""Timeframe parsing and annualization helpers."""

from __future__ import annotations

import re
from datetime import timedelta

_UNIT_SECONDS: dict[str, int] = {
    "s": 1,
    "m": 60,
    "h": 3600,
    "d": 86400,
    "w": 7 * 86400,
}

SECONDS_PER_YEAR_CRYPTO = 365.0 * 86400.0  # Crypto markets trade 24/7/365


def timeframe_to_seconds(timeframe: str) -> int:
    """Convert a standard exchange timeframe string (e.g. '15m', '1h', '4h', '1d') to seconds."""
    match = re.fullmatch(r"(\d+)([smhdw])", timeframe.strip().lower())
    if not match:
        raise ValueError(f"Unsupported timeframe format: '{timeframe}'")
    value = int(match.group(1))
    unit = match.group(2)
    if value <= 0:
        raise ValueError(f"Timeframe multiplier must be positive: '{timeframe}'")
    return value * _UNIT_SECONDS[unit]


def timeframe_to_ms(timeframe: str) -> int:
    """Convert timeframe string to milliseconds."""
    return timeframe_to_seconds(timeframe) * 1000


def timeframe_to_timedelta(timeframe: str) -> timedelta:
    """Convert timeframe string to timedelta."""
    return timedelta(seconds=timeframe_to_seconds(timeframe))


def periods_per_year(timeframe: str) -> float:
    """Number of bars per year assuming continuous 24/7/365 crypto trading."""
    return SECONDS_PER_YEAR_CRYPTO / float(timeframe_to_seconds(timeframe))


def timeframe_to_pandas_freq(timeframe: str) -> str:
    """Convert exchange timeframe string to a pandas resample frequency string."""
    match = re.fullmatch(r"(\d+)([smhdw])", timeframe.strip().lower())
    if not match:
        raise ValueError(f"Unsupported timeframe format: '{timeframe}'")
    value, unit = match.group(1), match.group(2)
    mapping = {"s": "s", "m": "min", "h": "h", "d": "D", "w": "W"}
    return f"{value}{mapping[unit]}"
