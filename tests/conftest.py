from __future__ import annotations

import pandas as pd
import pytest

from backtestkripto.config import AppConfig
from backtestkripto.data import synthetic_ohlcv


@pytest.fixture
def candles() -> pd.DataFrame:
    return synthetic_ohlcv(800, seed=17)


@pytest.fixture
def config() -> AppConfig:
    return AppConfig.from_dict({
        "backtest": {"symbols": ["BTC/USDT"], "timeframe": "1h", "market_type": "spot", "initial_capital": 10_000, "liquidate_at_end": True},
        "execution": {"maker_fee": 0.001, "taker_fee": 0.001, "slippage_bps": 2, "max_volume_participation": 1.0},
        "risk": {"risk_per_trade": 0.01, "max_position_pct": 0.5, "max_leverage": 1, "max_open_positions": 1},
        "strategy": {"name": "ema_crossover", "parameters": {"fast": 8, "slow": 21, "atr_period": 10, "stop_atr": 2.0, "take_profit_atr": 3.0}},
    })
