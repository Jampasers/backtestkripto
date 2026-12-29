"""Unit and regression tests for execution simulation, fees, slippage, stops, partial fills, and accounting."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pandas as pd
import pytest

from backtestkripto.config.schema import AppConfig, ExecutionSectionConfig
from backtestkripto.core.enums import (
    CollisionPolicy,
    OrderStatus,
    OrderType,
    PositionSide,
    Side,
    SignalDirection,
)
from backtestkripto.core.events import SignalEvent
from backtestkripto.core.models import Candle, Order, Position
from backtestkripto.engine.backtester import BacktestEngine
from backtestkripto.execution import (
    ExecutionSimulator,
    FeeModel,
    FixedSlippage,
    MarketImpactSlippage,
    PercentageSlippage,
    VolumeBasedSlippage,
)
from backtestkripto.strategies.base import Strategy, StrategyContext


def _candle(ts: datetime, o: float, h: float, lo: float, c: float, v: float = 100.0) -> Candle:
    return Candle(timestamp=ts, symbol="BTC/USDT", timeframe="1h", open=o, high=h, low=lo, close=c, volume=v)


def test_fee_and_slippage_models() -> None:
    fee = FeeModel(maker_fee=0.0002, taker_fee=0.0005)
    assert fee.calculate(10_000.0, is_maker=True) == pytest.approx(2.0)
    assert fee.calculate(10_000.0, is_maker=False) == pytest.approx(5.0)

    px, cost = FixedSlippage(2.5).apply(100.0, Side.BUY, 4.0, 100.0)
    assert px == pytest.approx(102.5)
    assert cost == pytest.approx(10.0)

    px_pct, _ = PercentageSlippage(10.0).apply(100.0, Side.SELL, 1.0, 100.0)
    assert px_pct == pytest.approx(99.9)

    px_vol, _ = VolumeBasedSlippage(base_bps=0.0, impact_coeff=0.1).apply(100.0, Side.BUY, 10.0, 100.0)
    assert px_vol == pytest.approx(101.0)

    px_imp, _ = MarketImpactSlippage(base_bps=0.0, impact_coeff=0.1).apply(100.0, Side.BUY, 25.0, 100.0)
    assert px_imp == pytest.approx(105.0)


def test_partial_fills_gap_through_stop_and_expiration() -> None:
    t0 = datetime(2024, 1, 1, 0, 0, tzinfo=UTC)
    cfg = ExecutionSectionConfig(
        fee_rate=0.001,
        slippage_bps=0.0,
        max_volume_participation=0.10,
        allow_partial_fills=True,
    )
    sim = ExecutionSimulator(cfg)

    # Order for 20 units on candle with volume 100 -> max fillable = 10 -> PARTIALLY_FILLED
    order = Order(
        order_id="ORD-1",
        symbol="BTC/USDT",
        side=Side.BUY,
        order_type=OrderType.MARKET,
        quantity=20.0,
        created_at=t0,
    )
    fill1 = sim.try_execute_order(order, _candle(t0 + timedelta(hours=1), 100, 105, 95, 102, v=100), 100_000)
    assert fill1 is not None
    assert fill1.quantity == pytest.approx(10.0)
    assert order.status == OrderStatus.PARTIALLY_FILLED

    fill2 = sim.try_execute_order(order, _candle(t0 + timedelta(hours=2), 102, 106, 100, 104, v=100), 100_000)
    assert fill2 is not None
    assert fill2.quantity == pytest.approx(10.0)
    assert order.status == OrderStatus.FILLED

    # Gap-through-stop: SELL STOP at 95, candle opens at 88 -> fills at 88 (not 95)
    stop_order = Order(
        order_id="ORD-2",
        symbol="BTC/USDT",
        side=Side.SELL,
        order_type=OrderType.STOP_MARKET,
        quantity=1.0,
        stop_price=95.0,
        reduce_only=True,
        created_at=t0,
    )
    stop_fill = sim.try_execute_order(stop_order, _candle(t0 + timedelta(hours=1), 88, 92, 85, 90, v=100), 10_000)
    assert stop_fill is not None
    assert stop_fill.price == pytest.approx(88.0)

    # Expired order must not fill
    exp_order = Order(
        order_id="ORD-3",
        symbol="BTC/USDT",
        side=Side.BUY,
        order_type=OrderType.LIMIT,
        quantity=1.0,
        price=90.0,
        created_at=t0,
        expires_at=t0 + timedelta(hours=1),
    )
    assert sim.try_execute_order(exp_order, _candle(t0 + timedelta(hours=2), 89, 95, 85, 90), 10_000) is None
    assert exp_order.status == OrderStatus.EXPIRED


def test_sl_tp_collision_policies() -> None:
    t0 = datetime(2024, 1, 1, tzinfo=UTC)
    pos = Position(
        position_id="POS-1",
        symbol="BTC/USDT",
        side=PositionSide.LONG,
        quantity=1.0,
        entry_price=100.0,
        opened_at=t0,
        stop_loss=95.0,
        take_profit=110.0,
    )
    # Candle hits BOTH 95 and 110; open=108 is closer to TP(110) than SL(95)
    bar = _candle(t0 + timedelta(hours=1), 108.0, 112.0, 92.0, 100.0)

    hit_cons = ExecutionSimulator(ExecutionSectionConfig(collision_policy=CollisionPolicy.CONSERVATIVE)).evaluate_position_stops(pos, bar)
    hit_opt = ExecutionSimulator(ExecutionSectionConfig(collision_policy=CollisionPolicy.OPTIMISTIC)).evaluate_position_stops(pos, bar)
    hit_prox = ExecutionSimulator(ExecutionSectionConfig(collision_policy=CollisionPolicy.OPEN_PROXIMITY)).evaluate_position_stops(pos, bar)

    assert hit_cons is not None and hit_cons.reason == "stop_loss"
    assert hit_opt is not None and hit_opt.reason == "take_profit"
    assert hit_prox is not None and hit_prox.reason == "take_profit"


class _OneShotPartialExitStrategy(Strategy):
    """Enters on bar 2, closes 50% on bar 4, closes remaining 50% on bar 6."""

    name = "one_shot_partial"

    def on_bar(self, context: StrategyContext) -> list[SignalEvent]:
        sym = "BTC/USDT"
        if context.bar_index == 2:
            return [
                SignalEvent(
                    timestamp=context.current_time,
                    symbol=sym,
                    direction=SignalDirection.LONG,
                    quantity_override=1.0,
                    stop_loss=90.0,
                    break_even_trigger_r=1.0,
                )
            ]
        if context.bar_index == 4:
            return [
                SignalEvent(
                    timestamp=context.current_time,
                    symbol=sym,
                    direction=SignalDirection.EXIT_LONG,
                    size_fraction=0.5,
                    tag="partial_tp",
                )
            ]
        if context.bar_index == 6:
            return [
                SignalEvent(
                    timestamp=context.current_time,
                    symbol=sym,
                    direction=SignalDirection.EXIT_LONG,
                    size_fraction=1.0,
                    tag="final_exit",
                )
            ]
        return []


def test_exact_accounting_identity_with_partial_closes_and_fees(tmp_path) -> None:
    t0 = datetime(2024, 1, 1, tzinfo=UTC)
    rows = []
    prices = [100, 100, 100, 100, 115, 120, 125, 130, 130]
    for i, px in enumerate(prices):
        rows.append(
            {
                "timestamp": t0 + timedelta(hours=i),
                "open": float(px),
                "high": float(px + 2),
                "low": float(px - 1),
                "close": float(px),
                "volume": 1000.0,
            }
        )
    df = pd.DataFrame(rows)

    cfg = AppConfig.model_validate(
        {
            "backtest": {
                "name": "Accounting Test",
                "exchange": "binance",
                "market_type": "spot",
                "symbol": "BTC/USDT",
                "timeframe": "1h",
                "start_date": "2024-01-01",
                "end_date": "2024-01-02",
                "initial_capital": 1_000.0,
                "db_path": str(tmp_path / "acct.db"),
            },
            "execution": {"fee_rate": 0.001, "slippage_bps": 10.0},
            "risk": {"max_open_positions": 2, "max_portfolio_exposure": 1.0, "max_leverage": 1.0},
            "strategy": {"name": "ema_crossover"},
        }
    )

    res = BacktestEngine(cfg, strategy=_OneShotPartialExitStrategy()).run({"BTC/USDT": df})
    assert len(res.trades) == 2
    assert res.trades[0].is_partial is True
    assert res.trades[1].is_partial is False
    assert len(res.open_positions_at_end) == 0

    # Exact accounting invariant: final_equity == initial_capital + sum(trade.net_pnl)
    total_trade_net = sum(t.net_pnl for t in res.trades)
    assert res.metrics["final_equity"] == pytest.approx(1_000.0 + total_trade_net, rel=1e-9, abs=1e-6)
    assert res.metrics["total_commission"] > 0
    assert res.metrics["total_slippage_cost"] > 0
