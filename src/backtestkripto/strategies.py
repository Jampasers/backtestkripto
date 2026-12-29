"""Built-in strategies and the causal custom-strategy contract."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
import pandas as pd

from backtestkripto.indicators import atr, bollinger, ema, macd, rsi


@dataclass(slots=True)
class SignalFrame:
    """Signals belong to the completed source candle and execute on the next bar."""
    direction: pd.Series
    stop_loss: pd.Series
    take_profit: pd.Series
    exit_long: pd.Series | None = None
    exit_short: pd.Series | None = None


class Strategy(Protocol):
    name: str

    def generate(self, frame: pd.DataFrame, parameters: dict[str, Any]) -> SignalFrame: ...


def _empty(frame: pd.DataFrame) -> SignalFrame:
    zeros = pd.Series(0, index=frame.index, dtype="int8")
    nan = pd.Series(np.nan, index=frame.index, dtype="float64")
    false = pd.Series(False, index=frame.index, dtype="bool")
    return SignalFrame(zeros, nan, nan, false, false.copy())


def generate_signals(name: str, frame: pd.DataFrame, parameters: dict[str, Any]) -> SignalFrame:
    close = frame["close"]
    result = _empty(frame)
    direction = result.direction.copy()
    stop = result.stop_loss.copy()
    take = result.take_profit.copy()
    exit_long = result.exit_long.copy()
    exit_short = result.exit_short.copy()
    atr_values = atr(frame, int(parameters.get("atr_period", 14)))

    if name == "ema_crossover":
        fast_n, slow_n = int(parameters.get("fast", 20)), int(parameters.get("slow", 50))
        if fast_n >= slow_n:
            raise ValueError("EMA fast must be smaller than slow")
        fast, slow = ema(close, fast_n), ema(close, slow_n)
        direction[(fast > slow) & (fast.shift(1) <= slow.shift(1))] = 1
        direction[(fast < slow) & (fast.shift(1) >= slow.shift(1))] = -1
        stop = close - direction * atr_values * float(parameters.get("stop_atr", 2.5))
        take = close + direction * atr_values * float(parameters.get("take_profit_atr", 4.0))
    elif name == "rsi_mean_reversion":
        period = int(parameters.get("period", 14))
        lower, upper = float(parameters.get("oversold", 30)), float(parameters.get("overbought", 70))
        value = rsi(close, period)
        direction[(value.shift(1) < lower) & (value >= lower)] = 1
        direction[(value.shift(1) > upper) & (value <= upper)] = -1
        stop = close - direction * atr_values * float(parameters.get("stop_atr", 2.0))
    elif name == "macd":
        fast, slow, signal_period = int(parameters.get("fast", 12)), int(parameters.get("slow", 26)), int(parameters.get("signal", 9))
        line, signal_line, _ = macd(close, fast, slow, signal_period)
        direction[(line > signal_line) & (line.shift(1) <= signal_line.shift(1))] = 1
        direction[(line < signal_line) & (line.shift(1) >= signal_line.shift(1))] = -1
        stop = close - direction * atr_values * float(parameters.get("stop_atr", 2.5))
    elif name == "bollinger":
        period, deviations = int(parameters.get("period", 20)), float(parameters.get("deviations", 2.0))
        middle, upper, lower = bollinger(close, period, deviations)
        direction[(close.shift(1) < lower.shift(1)) & (close >= lower)] = 1
        direction[(close.shift(1) > upper.shift(1)) & (close <= upper)] = -1
        stop = close - direction * atr_values * float(parameters.get("stop_atr", 2.0))
        take = middle
    elif name == "donchian":
        entry_n, exit_n = int(parameters.get("entry_period", 20)), int(parameters.get("exit_period", 10))
        upper = frame["high"].rolling(entry_n, min_periods=entry_n).max().shift(1)
        lower = frame["low"].rolling(entry_n, min_periods=entry_n).min().shift(1)
        direction[close > upper] = 1
        direction[close < lower] = -1
        exit_upper = frame["high"].rolling(exit_n, min_periods=exit_n).max().shift(1)
        exit_lower = frame["low"].rolling(exit_n, min_periods=exit_n).min().shift(1)
        exit_long, exit_short = close < exit_lower, close > exit_upper
        stop = close - direction * atr_values * float(parameters.get("stop_atr", 3.0))
    else:
        raise ValueError(f"Unknown strategy '{name}'")

    direction = direction.fillna(0).astype("int8")
    stop, take = stop.where(direction != 0), take.where(direction != 0)
    return SignalFrame(direction, stop, take, exit_long.fillna(False), exit_short.fillna(False))


def available_strategies() -> list[str]:
    return ["ema_crossover", "rsi_mean_reversion", "macd", "bollinger", "donchian"]
