"""End-to-end tests for all 8 built-in strategies, multi-symbol, multi-timeframe, and reproducibility."""

from __future__ import annotations

import pandas as pd
import pytest

from backtestkripto.config.schema import AppConfig
from backtestkripto.engine.backtester import BacktestEngine
from backtestkripto.strategies.builtin import BUILTIN_STRATEGY_NAMES


@pytest.mark.parametrize("strategy_name", BUILTIN_STRATEGY_NAMES)
def test_all_builtin_strategies_execute_cleanly(
    base_spot_config: AppConfig, btc_df: pd.DataFrame, strategy_name: str
) -> None:
    d = base_spot_config.model_dump(mode="python")
    d["strategy"]["name"] = strategy_name
    d["strategy"]["parameters"] = {}
    cfg = AppConfig.model_validate(d)

    res = BacktestEngine(cfg).run({"BTC/USDT": btc_df})
    assert len(res.equity_curve) == len(btc_df)
    assert res.metrics["final_equity"] > 0
    assert res.dataset_fingerprints["BTC/USDT"]


def test_reproducibility_bit_identical_results(
    base_spot_config: AppConfig, btc_df: pd.DataFrame
) -> None:
    r1 = BacktestEngine(base_spot_config).run({"BTC/USDT": btc_df}, run_id="fixed_1")
    r2 = BacktestEngine(base_spot_config).run({"BTC/USDT": btc_df}, run_id="fixed_2")

    assert r1.metrics["final_equity"] == r2.metrics["final_equity"]
    assert r1.metrics["sharpe_ratio"] == r2.metrics["sharpe_ratio"]
    assert len(r1.trades) == len(r2.trades)
    for t1, t2 in zip(r1.trades, r2.trades, strict=True):
        assert t1.entry_price == t2.entry_price
        assert t1.exit_price == t2.exit_price
        assert t1.net_pnl == t2.net_pnl


def test_multi_symbol_and_multi_timeframe_backtest(
    tmp_path, btc_df: pd.DataFrame, eth_df: pd.DataFrame
) -> None:
    cfg = AppConfig.model_validate(
        {
            "backtest": {
                "name": "Multi-Symbol MTF",
                "exchange": "binance",
                "market_type": "perpetual",
                "symbols": ["BTC/USDT", "ETH/USDT"],
                "timeframe": "1h",
                "higher_timeframes": ["4h"],
                "start_date": "2024-01-01",
                "end_date": "2024-02-01",
                "initial_capital": 20_000.0,
                "db_path": str(tmp_path / "mtf.db"),
            },
            "execution": {
                "fee_preset": "binance_futures",
                "slippage_bps": 3.0,
                "margin_mode": "isolated",
                "leverage": 2.0,
            },
            "risk": {
                "max_open_positions": 4,
                "max_portfolio_exposure": 2.0,
                "max_correlated_exposure": 1.2,
                "max_leverage": 3.0,
            },
            "strategy": {
                "name": "donchian_breakout",
                "mode": "long_short",
                "parameters": {
                    "entry_period": 15,
                    "exit_period": 8,
                    "trend_timeframe": "4h",
                    "trend_ema_period": 10,
                    "stop_loss_atr": 2.0,
                    "trailing_stop_pct": 0.03,
                },
            },
        }
    )
    res = BacktestEngine(cfg).run({"BTC/USDT": btc_df, "ETH/USDT": eth_df})
    assert len(res.equity_curve) == len(btc_df)
    assert set(res.dataset_fingerprints.keys()) == {"BTC/USDT", "ETH/USDT"}
    assert res.metrics["final_equity"] > 0
