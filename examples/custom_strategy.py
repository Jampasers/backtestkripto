"""Minimal custom strategy using the causal signal contract."""

import pandas as pd

from backtestkripto.indicators import ema
from backtestkripto.strategies import SignalFrame


def generate(frame: pd.DataFrame, parameters: dict) -> SignalFrame:
    fast = ema(frame["close"], int(parameters.get("fast", 10)))
    slow = ema(frame["close"], int(parameters.get("slow", 30)))
    direction = pd.Series(0, index=frame.index, dtype="int8")
    direction[(fast > slow) & (fast.shift(1) <= slow.shift(1))] = 1
    direction[(fast < slow) & (fast.shift(1) >= slow.shift(1))] = -1
    empty = pd.Series(float("nan"), index=frame.index)
    return SignalFrame(direction, empty, empty)
