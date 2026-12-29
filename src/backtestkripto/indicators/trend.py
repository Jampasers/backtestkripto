"""Trend technical indicators with strict causal calculation and warm-up NaN handling."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd


def sma(series: pd.Series, period: int) -> pd.Series:
    """Simple Moving Average."""
    if period <= 0:
        raise ValueError("period must be positive")
    return series.astype(float).rolling(window=period, min_periods=period).mean()


def ema(series: pd.Series, period: int) -> pd.Series:
    """Exponential Moving Average (standard alpha = 2 / (period + 1), NaN during warm-up)."""
    if period <= 0:
        raise ValueError("period must be positive")
    s = series.astype(float)
    result = s.ewm(span=period, adjust=False, min_periods=period).mean()
    return result


def wma(series: pd.Series, period: int) -> pd.Series:
    """Weighted Moving Average with linear weights 1..period."""
    if period <= 0:
        raise ValueError("period must be positive")
    weights = np.arange(1, period + 1, dtype=float)
    denom = float(weights.sum())
    return (
        series.astype(float)
        .rolling(window=period, min_periods=period)
        .apply(lambda x: float(np.dot(x, weights)) / denom, raw=True)
    )


def hma(series: pd.Series, period: int) -> pd.Series:
    """Hull Moving Average: WMA(2*WMA(n/2) - WMA(n), sqrt(n))."""
    if period <= 0:
        raise ValueError("period must be positive")
    half_period = max(1, period // 2)
    sqrt_period = max(1, int(math.sqrt(period)))
    raw_hma = 2.0 * wma(series, half_period) - wma(series, period)
    return wma(raw_hma, sqrt_period)


def adx(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    period: int = 14,
) -> pd.DataFrame:
    """Average Directional Index (ADX), +DI, and -DI using Wilder's smoothing."""
    if period <= 0:
        raise ValueError("period must be positive")
    h = high.astype(float)
    lo = low.astype(float)
    c = close.astype(float)

    prev_h = h.shift(1)
    prev_l = lo.shift(1)
    prev_c = c.shift(1)

    up_move = h - prev_h
    down_move = prev_l - lo

    plus_dm = pd.Series(
        np.where((up_move > down_move) & (up_move > 0), up_move, 0.0), index=h.index
    )
    minus_dm = pd.Series(
        np.where((down_move > up_move) & (down_move > 0), down_move, 0.0), index=h.index
    )

    tr = pd.concat(
        [(h - lo), (h - prev_c).abs(), (lo - prev_c).abs()],
        axis=1,
    ).max(axis=1)

    alpha = 1.0 / period
    atr_w = tr.ewm(alpha=alpha, adjust=False, min_periods=period).mean()
    plus_dm_w = plus_dm.ewm(alpha=alpha, adjust=False, min_periods=period).mean()
    minus_dm_w = minus_dm.ewm(alpha=alpha, adjust=False, min_periods=period).mean()

    plus_di = 100.0 * (plus_dm_w / atr_w.replace(0.0, np.nan))
    minus_di = 100.0 * (minus_dm_w / atr_w.replace(0.0, np.nan))
    di_sum = (plus_di + minus_di).replace(0.0, np.nan)
    dx = 100.0 * (plus_di - minus_di).abs() / di_sum
    adx_series = dx.ewm(alpha=alpha, adjust=False, min_periods=period).mean()

    return pd.DataFrame(
        {"adx": adx_series, "plus_di": plus_di, "minus_di": minus_di},
        index=h.index,
    )


def ichimoku(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    tenkan_period: int = 9,
    kijun_period: int = 26,
    senkou_b_period: int = 52,
    displacement: int = 26,
) -> pd.DataFrame:
    """Causal Ichimoku Cloud components (Tenkan, Kijun, Senkou Span A/B shifted forward by displacement).

    Note: Senkou Spans are shifted *forward* (using past values `t - displacement` to evaluate the
    current cloud at bar `t`), which is 100% causal with zero look-ahead bias.
    """
    h = high.astype(float)
    lo = low.astype(float)

    tenkan = (h.rolling(tenkan_period, min_periods=tenkan_period).max() + lo.rolling(tenkan_period, min_periods=tenkan_period).min()) / 2.0
    kijun = (h.rolling(kijun_period, min_periods=kijun_period).max() + lo.rolling(kijun_period, min_periods=kijun_period).min()) / 2.0
    senkou_a = ((tenkan + kijun) / 2.0).shift(displacement)
    senkou_b = (
        (
            h.rolling(senkou_b_period, min_periods=senkou_b_period).max()
            + lo.rolling(senkou_b_period, min_periods=senkou_b_period).min()
        )
        / 2.0
    ).shift(displacement)

    return pd.DataFrame(
        {
            "tenkan_sen": tenkan,
            "kijun_sen": kijun,
            "senkou_span_a": senkou_a,
            "senkou_span_b": senkou_b,
            "close_lag_reference": close.astype(float).shift(displacement),
        },
        index=h.index,
    )
