"""Shared pytest fixtures for BacktestKripto."""

from __future__ import annotations

import pandas as pd
import pytest

from backtestkripto.config.schema import AppConfig
from backtestkripto.data.synthetic import generate_synthetic_ohlcv


@pytest.fixture
def btc_df() -> pd.DataFrame:
    return generate_synthetic_ohlcv(n_bars=300, start_price=40_000.0, seed=42)


@pytest.fixture
def eth_df() -> pd.DataFrame:
    return generate_synthetic_ohlcv(n_bars=300, start_price=2_500.0, seed=99)


@pytest.fixture
def base_spot_config(tmp_path) -> AppConfig:
    return AppConfig.model_validate(
        {
            "backtest": {
                "name": "Test Spot EMA",
                "exchange": "binance",
                "market_type": "spot",
                "symbol": "BTC/USDT",
                "timeframe": "1h",
                "start_date": "2024-01-01",
                "end_date": "2024-02-01",
                "initial_capital": 10_000.0,
                "quote_currency": "USDT",
                "db_path": str(tmp_path / "results.db"),
                "data_dir": str(tmp_path / "cache"),
                "seed": 42,
            },
            "execution": {
                "fee_rate": 0.001,
                "maker_fee": 0.001,
                "taker_fee": 0.001,
                "slippage_bps": 5.0,
            },
            "risk": {
                "sizing_method": "risk_based",
                "max_risk_per_trade": 0.01,
                "max_drawdown": 0.30,
                "max_open_positions": 3,
                "max_leverage": 1.0,
            },
            "strategy": {
                "name": "ema_crossover",
                "mode": "long_only",
                "parameters": {
                    "fast_period": 8,
                    "slow_period": 21,
                    "stop_loss_atr": 2.0,
                    "take_profit_atr": 3.0,
                },
            },
        }
    )
