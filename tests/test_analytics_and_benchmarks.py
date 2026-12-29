"""Mathematical validation tests for performance analytics and Buy-and-Hold benchmarks."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pandas as pd
import pytest

from backtestkripto.analytics import (
    compare_with_benchmark,
    compute_buy_and_hold_benchmark,
    compute_performance_metrics,
)
from backtestkripto.core.enums import PositionSide
from backtestkripto.core.models import EquitySnapshot, Trade


def test_performance_metrics_exact_formulas() -> None:
    t0 = datetime(2024, 1, 1, tzinfo=UTC)
    # 5 daily snapshots: 100 -> 110 -> 99 (10% DD from 110) -> 105 -> 120
    equities = [100.0, 110.0, 99.0, 105.0, 120.0]
    curve = [
        EquitySnapshot(
            timestamp=t0 + timedelta(days=i),
            cash=eq,
            equity=eq,
            unrealized_pnl=0.0,
            realized_pnl=eq - 100.0,
            margin_used=0.0,
            gross_exposure=0.0,
            net_exposure=0.0,
            open_positions=0,
        )
        for i, eq in enumerate(equities)
    ]
    trades = [
        Trade(
            trade_id="T1",
            position_id="P1",
            symbol="BTC/USDT",
            side=PositionSide.LONG,
            entry_time=t0,
            exit_time=t0 + timedelta(days=1),
            entry_price=100.0,
            exit_price=110.0,
            quantity=1.0,
            gross_pnl=30.0,
            commission=0.0,
            funding_pnl=0.0,
            slippage_cost=0.0,
            net_pnl=30.0,
            return_pct=0.30,
            r_multiple=3.0,
            holding_seconds=86400.0,
            exit_reason="take_profit",
        ),
        Trade(
            trade_id="T2",
            position_id="P2",
            symbol="BTC/USDT",
            side=PositionSide.LONG,
            entry_time=t0 + timedelta(days=1),
            exit_time=t0 + timedelta(days=2),
            entry_price=110.0,
            exit_price=100.0,
            quantity=1.0,
            gross_pnl=-10.0,
            commission=0.0,
            funding_pnl=0.0,
            slippage_cost=0.0,
            net_pnl=-10.0,
            return_pct=-0.10,
            r_multiple=-1.0,
            holding_seconds=86400.0,
            exit_reason="stop_loss",
        ),
    ]

    m = compute_performance_metrics(
        equity_curve=curve,
        trades=trades,
        initial_capital=100.0,
        timeframe="1d",
        risk_free_rate=0.0,
    )
    assert m["net_profit"] == pytest.approx(20.0)
    assert m["total_return"] == pytest.approx(0.20)
    assert m["max_drawdown"] == pytest.approx(11.0 / 110.0, rel=1e-9)
    assert m["profit_factor"] == pytest.approx(3.0)
    assert m["win_rate"] == pytest.approx(0.5)
    assert m["expectancy"] == pytest.approx(10.0)
    assert m["avg_r_multiple"] == pytest.approx(1.0)
    assert m["max_drawdown_duration_hours"] == pytest.approx(48.0)


def test_buy_and_hold_benchmark_and_comparison(btc_df: pd.DataFrame) -> None:
    bench = compute_buy_and_hold_benchmark(
        df=btc_df,
        symbol="BTC/USDT",
        initial_capital=10_000.0,
        timeframe="1h",
        fee_rate=0.001,
    )
    assert bench["symbol"] == "BTC/USDT"
    assert len(bench["equity_curve"]) == len(btc_df)

    # Identical equity curve should have beta ~= 1.0 and excess return ~= 0.0
    curve = [
        EquitySnapshot(
            timestamp=pd.Timestamp(row["timestamp"]).to_pydatetime(),
            cash=row["equity"],
            equity=row["equity"],
            unrealized_pnl=0.0,
            realized_pnl=0.0,
            margin_used=0.0,
            gross_exposure=0.0,
            net_exposure=0.0,
            open_positions=0,
        )
        for row in bench["equity_curve"]
    ]
    comp = compare_with_benchmark(curve, bench, timeframe="1h")
    assert comp["beta"] == pytest.approx(1.0, abs=1e-4)
    assert comp["excess_return"] == pytest.approx(0.0, abs=1e-6)
