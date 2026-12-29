"""Causal, vectorized technical indicators and timeframe utilities."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd


def timeframe_delta(timeframe: str) -> pd.Timedelta:
    match = re.fullmatch(r"(\d+)([mhdw])", timeframe.lower())
    if not match:
        raise ValueError(f"Unsupported timeframe: {timeframe}")
    count, unit = int(match.group(1)), match.group(2)
    seconds = count * {"m": 60, "h": 3600, "d": 86400, "w": 604800}[unit]
    return pd.Timedelta(seconds, unit="s")


def sma(series: pd.Series, period: int) -> pd.Series:
    _check_period(period)
    return series.rolling(period, min_periods=period).mean()


def ema(series: pd.Series, period: int) -> pd.Series:
    _check_period(period)
    return series.ewm(span=period, adjust=False, min_periods=period).mean()


def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    _check_period(period)
    change = series.diff()
    gain = change.clip(lower=0).ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    loss = -change.clip(upper=0).ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    rs = gain / loss.replace(0, np.nan)
    result = 100 - 100 / (1 + rs)
    result = result.mask((loss == 0) & (gain > 0), 100.0)
    return result.mask((loss == 0) & (gain == 0), 50.0)


def macd(series: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> tuple[pd.Series, pd.Series, pd.Series]:
    if fast >= slow:
        raise ValueError("MACD fast period must be smaller than slow period")
    line = ema(series, fast) - ema(series, slow)
    signal_line = ema(line, signal)
    return line, signal_line, line - signal_line


def atr(frame: pd.DataFrame, period: int = 14) -> pd.Series:
    _check_period(period)
    previous = frame["close"].shift(1)
    true_range = pd.concat([
        frame["high"] - frame["low"],
        (frame["high"] - previous).abs(),
        (frame["low"] - previous).abs(),
    ], axis=1).max(axis=1)
    return true_range.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()


def bollinger(series: pd.Series, period: int = 20, deviations: float = 2.0) -> tuple[pd.Series, pd.Series, pd.Series]:
    middle = sma(series, period)
    std = series.rolling(period, min_periods=period).std(ddof=0)
    return middle, middle + deviations * std, middle - deviations * std


def _check_period(period: int) -> None:
    if not isinstance(period, int) or period < 1:
        raise ValueError("Indicator periods must be positive integers")
