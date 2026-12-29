"""Tests for futures leverage, funding payments, isolated liquidation, and cross liquidation."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pandas as pd
import pytest

from backtestkripto.config.schema import AppConfig
from backtestkripto.core.enums import SignalDirection
from backtestkripto.core.events import SignalEvent
from backtestkripto.engine.backtester import BacktestEngine
from backtestkripto.strategies.base import Strategy, StrategyContext


class _EnterOnceStrategy(Strategy):
    name = "enter_once"

    def __init__(self, direction: SignalDirection, qty: float) -> None:
        super().__init__()
        self._dir = direction
        self._qty = qty

    def on_bar(self, context: StrategyContext) -> list[SignalEvent]:
        if context.bar_index == 0:
            return [
                SignalEvent(
                    timestamp=context.current_time,
                    symbol="BTC/USDT:USDT",
                    direction=self._dir,
                    quantity_override=self._qty,
                )
            ]
        return []


def test_isolated_futures_liquidation_triggers_on_sharp_drop(tmp_path) -> None:
    t0 = datetime(2024, 1, 1, tzinfo=UTC)
    # 10x long entered at 100 -> liq price ~= 100 * (1 - 0.1 + 0.005) = 90.5
    bars = [
        (100, 101, 99, 100),  # bar 0: signal generated
        (100, 101, 99, 100),  # bar 1: fills long at 100
        (99, 100, 88, 89),    # bar 2: drops to 88 -> triggers isolated liquidation!
        (89, 95, 88, 94),
    ]
    df = pd.DataFrame(
        [
            {"timestamp": t0 + timedelta(hours=i), "open": o, "high": h, "low": lo, "close": c, "volume": 1000.0}
            for i, (o, h, lo, c) in enumerate(bars)
        ]
    )
    cfg = AppConfig.model_validate(
        {
            "backtest": {
                "name": "Futures Liq",
                "exchange": "binance",
                "market_type": "perpetual",
                "symbol": "BTC/USDT:USDT",
                "timeframe": "1h",
                "start_date": "2024-01-01",
                "end_date": "2024-01-02",
                "initial_capital": 1_000.0,
                "db_path": str(tmp_path / "fut.db"),
            },
            "execution": {
                "fee_rate": 0.0005,
                "slippage_bps": 0.0,
                "margin_mode": "isolated",
                "leverage": 10.0,
                "maintenance_margin_rate": 0.005,
            },
            "risk": {"max_leverage": 10.0, "max_portfolio_exposure": 10.0},
            "strategy": {"name": "ema_crossover"},
        }
    )

    res = BacktestEngine(cfg, strategy=_EnterOnceStrategy(SignalDirection.LONG, 10.0)).run(
        {"BTC/USDT:USDT": df}
    )
    assert len(res.trades) == 1
    assert res.trades[0].exit_reason == "liquidation"
    assert res.trades[0].net_pnl < 0
    assert len(res.open_positions_at_end) == 0


def test_perpetual_funding_payments_long_pays_short_receives(tmp_path) -> None:
    t0 = datetime(2024, 1, 1, 0, 0, tzinfo=UTC)
    rows = []
    for i in range(12):
        rows.append(
            {
                "timestamp": t0 + timedelta(hours=i),
                "open": 100.0,
                "high": 100.5,
                "low": 99.5,
                "close": 100.0,
                "volume": 1000.0,
                "funding_rate": 0.001 if i == 8 else 0.0,  # 0.1% positive funding at hour 8
            }
        )
    df = pd.DataFrame(rows)

    cfg = AppConfig.model_validate(
        {
            "backtest": {
                "name": "Funding Test",
                "exchange": "binance",
                "market_type": "perpetual",
                "symbol": "BTC/USDT:USDT",
                "timeframe": "1h",
                "start_date": "2024-01-01",
                "end_date": "2024-01-02",
                "initial_capital": 1_000.0,
                "db_path": str(tmp_path / "fund.db"),
            },
            "execution": {
                "fee_rate": 0.0,
                "slippage_bps": 0.0,
                "margin_mode": "isolated",
                "leverage": 2.0,
            },
            "risk": {"max_leverage": 5.0, "max_portfolio_exposure": 5.0},
            "strategy": {"name": "ema_crossover"},
        }
    )

    # 10 units @ $100 = $1,000 notional; 0.1% funding = $1.00
    long_res = BacktestEngine(cfg, strategy=_EnterOnceStrategy(SignalDirection.LONG, 10.0)).run(
        {"BTC/USDT:USDT": df}
    )
    short_res = BacktestEngine(cfg, strategy=_EnterOnceStrategy(SignalDirection.SHORT, 10.0)).run(
        {"BTC/USDT:USDT": df}
    )

    assert long_res.metrics["final_equity"] == pytest.approx(999.0, abs=1e-6)
    assert short_res.metrics["final_equity"] == pytest.approx(1001.0, abs=1e-6)
