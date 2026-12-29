"""Deterministic synthetic OHLCV dataset generator strictly for unit/regression testing and benchmarks."""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import pandas as pd

from backtestkripto.utils.timeframes import timeframe_to_timedelta


def generate_synthetic_ohlcv(
    *,
    n_bars: int = 500,
    start: datetime | str = "2024-01-01T00:00:00+00:00",
    timeframe: str = "1h",
    start_price: float = 40_000.0,
    drift: float = 0.0002,
    volatility: float = 0.012,
    seed: int = 42,
    regime_wave: bool = True,
    include_funding: bool = False,
) -> pd.DataFrame:
    """Generate a deterministic, mathematically valid OHLCV DataFrame for testing.

    Strictly intended for automated tests and performance benchmarks—never used as a
    silent fallback in production data loading.
    """
    rng = np.random.default_rng(seed)
    start_dt = (
        datetime.fromisoformat(start.replace("Z", "+00:00"))
        if isinstance(start, str)
        else start
    )
    if start_dt.tzinfo is None:
        start_dt = start_dt.replace(tzinfo=UTC)

    step = timeframe_to_timedelta(timeframe)
    timestamps = [start_dt + step * i for i in range(n_bars)]

    t = np.arange(n_bars, dtype=float)
    wave = 0.0018 * np.sin(2.0 * np.pi * t / 120.0) if regime_wave else np.zeros(n_bars)
    log_returns = drift + wave + rng.normal(0.0, volatility, size=n_bars)
    closes = start_price * np.exp(np.cumsum(log_returns))

    opens = np.empty(n_bars, dtype=float)
    opens[0] = start_price
    opens[1:] = closes[:-1]

    intrabar_spread = np.abs(rng.normal(0.0, volatility * 0.65, size=n_bars))
    highs = np.maximum(opens, closes) * (1.0 + intrabar_spread)
    lows = np.minimum(opens, closes) * np.maximum(0.05, 1.0 - intrabar_spread)
    volumes = np.exp(rng.normal(np.log(250.0), 0.5, size=n_bars))

    data: dict[str, object] = {
        "timestamp": pd.to_datetime(timestamps, utc=True),
        "open": opens,
        "high": highs,
        "low": lows,
        "close": closes,
        "volume": volumes,
    }
    if include_funding:
        # 8h funding rates around +0.01% (1 bps)
        funding = np.where((np.arange(n_bars) % 8) == 0, 0.0001, 0.0)
        data["funding_rate"] = funding

    return pd.DataFrame(data)
