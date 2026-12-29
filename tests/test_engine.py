from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from backtestkripto.config import AppConfig
from backtestkripto.engine import BacktestEngine


def test_engine_generates_reproducible_result(config, candles):
    first = BacktestEngine(config).run({"BTC/USDT": candles})
    second = BacktestEngine(config).run({"BTC/USDT": candles})
    assert len(first.equity_curve) == len(candles)
    assert first.metrics["final_equity"] == pytest.approx(second.metrics["final_equity"])
    assert first.metrics["total_fees"] >= 0
    assert first.metrics["estimated_slippage_cost"] >= 0


def test_signal_executes_no_earlier_than_next_bar(config, candles):
    result = BacktestEngine(config).run({"BTC/USDT": candles})
    for order in result.orders[result.orders.action == "open"].itertuples():
        assert pd.Timestamp(order.timestamp) > pd.Timestamp(order.signal_time)


def test_spot_never_opens_short(config, candles):
    result = BacktestEngine(config).run({"BTC/USDT": candles})
    opens = result.orders[result.orders.action == "open"]
    assert not (opens.side == "sell").any()
    assert result.metrics["final_equity"] > 0


def test_perpetual_can_take_short(config, candles):
    raw = config.to_dict()
    raw["backtest"]["market_type"] = "perpetual"
    perp = AppConfig.from_dict(raw)
    result = BacktestEngine(perp).run({"BTC/USDT": candles})
    assert result.metrics["final_equity"] > 0
    assert set(result.trades.side.unique()).issubset({"long", "short"}) if not result.trades.empty else True


def test_rejects_missing_symbol(config, candles):
    with pytest.raises(ValueError, match="Missing configured"):
        BacktestEngine(config).run({"ETH/USDT": candles})


def test_invalid_config_fails_fast():
    with pytest.raises(ValueError):
        AppConfig.from_dict({"backtest": {"initial_capital": -1}})


def test_perpetual_funding_is_settled(config, candles):
    raw = config.to_dict()
    raw["backtest"]["market_type"] = "perpetual"
    raw["risk"].update({"risk_per_trade": 0.05, "max_leverage": 3, "max_position_pct": 1.0})
    raw["execution"].update({"funding_rate_per_8h": 0.002, "slippage_bps": 0})
    raw["strategy"]["parameters"].update({"stop_atr": 15, "take_profit_atr": 30})
    result = BacktestEngine(AppConfig.from_dict(raw)).run({"BTC/USDT": candles})
    assert result.metrics["net_funding_paid"] != 0
    assert result.trades["funding_cashflow"].abs().sum() > 0
    assert result.metrics["final_equity"] == pytest.approx(10_000 + result.trades["net_pnl"].sum(), abs=1e-6)


def test_perpetual_liquidation_is_recorded(config):
    n = 200
    close = np.empty(n)
    for i in range(n):
        if i < 50:
            close[i] = 100 + np.sin(i / 3) * 2
        elif i < 130:
            close[i] = 100 + (i - 50) * 0.8
        else:
            close[i] = 164 - (i - 130) * 0.05
    close[140:] *= 0.5
    open_price = np.r_[close[0], close[:-1]]
    high = np.maximum(open_price, close) * 1.005
    low = np.minimum(open_price, close) * 0.995
    low[140] = close[140] * 0.8
    candles = pd.DataFrame({
        "timestamp": pd.date_range("2024-01-01", periods=n, freq="1h", tz="UTC"),
        "open": open_price, "high": high, "low": low, "close": close,
        "volume": np.full(n, 100_000.0),
    })
    raw = config.to_dict()
    raw["backtest"].update({"market_type": "perpetual", "initial_capital": 10_000})
    raw["execution"].update({"taker_fee": 0, "slippage_bps": 0, "maintenance_margin_rate": 0.005, "liquidation_fee_rate": 0.005})
    raw["risk"].update({"risk_per_trade": 1, "max_position_pct": 1, "max_leverage": 5, "max_portfolio_exposure": 1, "max_drawdown": 0.99, "max_daily_loss": 0.99})
    raw["strategy"]["parameters"].update({"fast": 5, "slow": 20, "atr_period": 5, "stop_atr": 3, "take_profit_atr": 1000})
    result = BacktestEngine(AppConfig.from_dict(raw)).run({"BTC/USDT": candles})
    assert result.metrics["liquidations"] == 1
    assert "liquidation" in result.trades.reason.values


def test_spot_bearish_cross_exits_long_without_rejected_short():
    close = np.concatenate([
        np.linspace(140, 100, 80),
        np.linspace(100, 140, 80),
        np.linspace(140, 90, 80),
    ])
    open_price = np.r_[close[0], close[:-1]]
    candles = pd.DataFrame({
        "timestamp": pd.date_range("2024-01-01", periods=len(close), freq="1h", tz="UTC"),
        "open": open_price,
        "high": np.maximum(open_price, close) + 0.2,
        "low": np.minimum(open_price, close) - 0.2,
        "close": close,
        "volume": np.full(len(close), 1_000.0),
    })
    config = AppConfig.from_dict({
        "backtest": {
            "symbols": ["BTC/USDT"], "timeframe": "1h", "market_type": "spot",
            "initial_capital": 10_000, "liquidate_at_end": True,
        },
        "execution": {
            "maker_fee": 0, "taker_fee": 0, "slippage_bps": 0,
            "max_volume_participation": 1,
        },
        "risk": {
            "risk_per_trade": 0.01, "max_position_pct": 0.95, "max_leverage": 1,
            "max_open_positions": 1, "max_portfolio_exposure": 1,
            "max_drawdown": 0.99, "max_daily_loss": 0.99,
        },
        "strategy": {
            "name": "ema_crossover",
            "parameters": {
                "fast": 3, "slow": 10, "atr_period": 5,
                "stop_atr": 1_000, "take_profit_atr": 1_000,
            },
        },
    })

    result = BacktestEngine(config).run({"BTC/USDT": candles})

    assert "bearish_signal_exit" in result.trades.reason.values
    assert not (result.orders.reason == "spot_short_not_supported").any()
    assert not (result.orders.action == "reject").any()
    opens = result.orders[result.orders.action == "open"]
    assert set(opens.side) == {"buy"}


def test_entry_volume_cap_uses_previous_completed_bar(config, candles):
    from backtestkripto.strategies import generate_signals

    signals = generate_signals("ema_crossover", candles, config.strategy.parameters)
    bullish_indices = np.flatnonzero(signals.direction.to_numpy() == 1)
    assert len(bullish_indices) > 0
    signal_index = int(bullish_indices[0])
    entry_index = signal_index + 1
    assert entry_index < len(candles)

    modified = candles.copy()
    modified.loc[signal_index, "volume"] = 0.001
    modified.loc[entry_index, "volume"] = 1_000_000.0

    raw = config.to_dict()
    raw["execution"]["max_volume_participation"] = 0.5
    result = BacktestEngine(AppConfig.from_dict(raw)).run({"BTC/USDT": modified})

    opening_orders = result.orders[result.orders.action == "open"]
    assert not opening_orders.empty
    first_open = opening_orders.iloc[0]
    assert first_open["timestamp"] == modified.timestamp.iloc[entry_index]
    assert first_open["reference_volume"] == pytest.approx(0.001)
    assert first_open["volume_cap"] == pytest.approx(0.0005)
    assert first_open["quantity"] <= first_open["volume_cap"] + 1e-12

