"""Momentum technical indicators."""

from __future__ import annotations

import numpy as np
import pandas as pd

from backtestkripto.indicators.trend import ema


def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    """Wilder's Relative Strength Index (0..100)."""
    if period <= 0:
        raise ValueError("period must be positive")
    delta = series.astype(float).diff()
    gains = delta.clip(lower=0.0)
    losses = (-delta).clip(lower=0.0)

    alpha = 1.0 / period
    avg_gain = gains.ewm(alpha=alpha, adjust=False, min_periods=period).mean()
    avg_loss = losses.ewm(alpha=alpha, adjust=False, min_periods=period).mean()

    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    result = 100.0 - (100.0 / (1.0 + rs))
    # Handle zero-loss edge case (pure uptrend -> RSI = 100) and flat edge case (50)
    zero_loss = (avg_loss == 0.0) & avg_gain.notna()
    zero_both = zero_loss & (avg_gain == 0.0)
    result = result.where(~zero_loss, 100.0)
    result = result.where(~zero_both, 50.0)
    return result


def macd(
    series: pd.Series,
    fast_period: int = 12,
    slow_period: int = 26,
    signal_period: int = 9,
) -> pd.DataFrame:
    """Moving Average Convergence Divergence (MACD line, signal line, histogram)."""
    if fast_period >= slow_period:
        raise ValueError("fast_period must be strictly less than slow_period")
    fast_ema = ema(series, fast_period)
    slow_ema = ema(series, slow_period)
    macd_line = fast_ema - slow_ema
    signal_line = macd_line.ewm(span=signal_period, adjust=False, min_periods=signal_period).mean()
    histogram = macd_line - signal_line
    return pd.DataFrame(
        {"macd": macd_line, "signal": signal_line, "histogram": histogram},
        index=series.index,
    )


def stochastic(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    k_period: int = 14,
    d_period: int = 3,
    smooth_k: int = 1,
) -> pd.DataFrame:
    """Stochastic Oscillator (%K and %D)."""
    h = high.astype(float)
    lo = low.astype(float)
    c = close.astype(float)

    lowest_low = lo.rolling(window=k_period, min_periods=k_period).min()
    highest_high = h.rolling(window=k_period, min_periods=k_period).max()
    denom = (highest_high - lowest_low).replace(0.0, np.nan)
    raw_k = 100.0 * (c - lowest_low) / denom
    k = raw_k.rolling(window=smooth_k, min_periods=smooth_k).mean() if smooth_k > 1 else raw_k
    d = k.rolling(window=d_period, min_periods=d_period).mean()
    return pd.DataFrame({"stoch_k": k, "stoch_d": d}, index=c.index)


def cci(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    period: int = 20,
) -> pd.Series:
    """Commodity Channel Index."""
    if period <= 0:
        raise ValueError("period must be positive")
    tp = (high.astype(float) + low.astype(float) + close.astype(float)) / 3.0
    tp_sma = tp.rolling(window=period, min_periods=period).mean()
    mad = tp.rolling(window=period, min_periods=period).apply(
        lambda x: float(np.mean(np.abs(x - np.mean(x)))), raw=True
    )
    return (tp - tp_sma) / (0.015 * mad.replace(0.0, np.nan))


def roc(series: pd.Series, period: int = 12) -> pd.Series:
    """Rate of Change in percent: 100 * (close_t - close_{t-n}) / close_{t-n}."""
    if period <= 0:
        raise ValueError("period must be positive")
    s = series.astype(float)
    prev = s.shift(period).replace(0.0, np.nan)
    return 100.0 * (s - prev) / prev


def williams_r(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    period: int = 14,
) -> pd.Series:
    """Williams %R (-100..0)."""
    if period <= 0:
        raise ValueError("period must be positive")
    h = high.astype(float)
    lo = low.astype(float)
    c = close.astype(float)
    hh = h.rolling(window=period, min_periods=period).max()
    ll = lo.rolling(window=period, min_periods=period).min()
    denom = (hh - ll).replace(0.0, np.nan)
    return -100.0 * (hh - c) / denom
