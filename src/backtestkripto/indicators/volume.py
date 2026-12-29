"""Volume technical indicators."""

from __future__ import annotations

import numpy as np
import pandas as pd

from backtestkripto.indicators.trend import sma


def obv(close: pd.Series, volume: pd.Series) -> pd.Series:
    """On-Balance Volume."""
    c = close.astype(float)
    v = volume.astype(float)
    direction = np.sign(c.diff().fillna(0.0))
    return (direction * v).cumsum()


def vwap(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    volume: pd.Series,
    window: int | None = None,
) -> pd.Series:
    """Volume-Weighted Average Price (cumulative or rolling window)."""
    tp = (high.astype(float) + low.astype(float) + close.astype(float)) / 3.0
    v = volume.astype(float)
    pv = tp * v
    if window is not None:
        if window <= 0:
            raise ValueError("window must be positive")
        cum_pv = pv.rolling(window=window, min_periods=window).sum()
        cum_v = v.rolling(window=window, min_periods=window).sum()
    else:
        cum_pv = pv.cumsum()
        cum_v = v.cumsum()
    return cum_pv / cum_v.replace(0.0, np.nan)


def mfi(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    volume: pd.Series,
    period: int = 14,
) -> pd.Series:
    """Money Flow Index (0..100)."""
    if period <= 0:
        raise ValueError("period must be positive")
    tp = (high.astype(float) + low.astype(float) + close.astype(float)) / 3.0
    raw_mf = tp * volume.astype(float)
    tp_diff = tp.diff()

    pos_mf = pd.Series(np.where(tp_diff > 0, raw_mf, 0.0), index=tp.index)
    neg_mf = pd.Series(np.where(tp_diff < 0, raw_mf, 0.0), index=tp.index)

    pos_sum = pos_mf.rolling(window=period, min_periods=period).sum()
    neg_sum = neg_mf.rolling(window=period, min_periods=period).sum()

    ratio = pos_sum / neg_sum.replace(0.0, np.nan)
    result = 100.0 - (100.0 / (1.0 + ratio))
    result = result.where(~((neg_sum == 0.0) & (pos_sum > 0.0)), 100.0)
    result = result.where(~((neg_sum == 0.0) & (pos_sum == 0.0)), 50.0)
    return result


def volume_sma(volume: pd.Series, period: int = 20) -> pd.Series:
    """Simple Moving Average of volume."""
    return sma(volume, period)
