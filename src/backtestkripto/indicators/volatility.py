"""Volatility technical indicators."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from backtestkripto.indicators.trend import ema, sma


def atr(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    period: int = 14,
) -> pd.Series:
    """Average True Range using Wilder's smoothing."""
    if period <= 0:
        raise ValueError("period must be positive")
    h = high.astype(float)
    lo = low.astype(float)
    prev_c = close.astype(float).shift(1)
    tr = pd.concat([(h - lo), (h - prev_c).abs(), (lo - prev_c).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()


def bollinger_bands(
    series: pd.Series,
    period: int = 20,
    std_dev: float = 2.0,
) -> pd.DataFrame:
    """Bollinger Bands (middle, upper, lower, bandwidth, percent_b)."""
    if period <= 0:
        raise ValueError("period must be positive")
    s = series.astype(float)
    mid = sma(s, period)
    std = s.rolling(window=period, min_periods=period).std(ddof=0)
    upper = mid + std_dev * std
    lower = mid - std_dev * std
    bandwidth = (upper - lower) / mid.replace(0.0, np.nan)
    percent_b = (s - lower) / (upper - lower).replace(0.0, np.nan)
    return pd.DataFrame(
        {
            "middle": mid,
            "upper": upper,
            "lower": lower,
            "bandwidth": bandwidth,
            "percent_b": percent_b,
        },
        index=s.index,
    )


def keltner_channels(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    ema_period: int = 20,
    atr_period: int = 10,
    atr_multiplier: float = 2.0,
) -> pd.DataFrame:
    """Keltner Channels (middle EMA, upper, lower)."""
    mid = ema(close, ema_period)
    atr_val = atr(high, low, close, atr_period)
    upper = mid + atr_multiplier * atr_val
    lower = mid - atr_multiplier * atr_val
    return pd.DataFrame({"middle": mid, "upper": upper, "lower": lower}, index=close.index)


def historical_volatility(
    series: pd.Series,
    period: int = 20,
    periods_per_year: float = 365.0 * 24.0,
) -> pd.Series:
    """Annualized rolling log-return volatility."""
    if period <= 1:
        raise ValueError("period must be > 1")
    s = series.astype(float)
    log_ret = np.log(s / s.shift(1))
    return log_ret.rolling(window=period, min_periods=period).std(ddof=1) * math.sqrt(
        periods_per_year
    )
