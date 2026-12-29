"""Tests for anti-lookahead execution timing, prefix invariance, and active risk enforcement."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pandas as pd

from backtestkripto.config.schema import AppConfig
from backtestkripto.core.enums import SignalDirection
from backtestkripto.core.events import SignalEvent
from backtestkripto.engine.backtester import BacktestEngine
from backtestkripto.research.validation import detect_lookahead_bias
from backtestkripto.strategies.base import Strategy, StrategyContext


class _LeakyFutureStrategy(Strategy):
    """Deliberately leaks future close prices via negative shift to verify our detector catches it."""

    name = "leaky_future"

    def compute_indicators(self, symbol: str, df: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame({"future_close": df["close"].shift(-5)}, index=df.index)

    def on_bar(self, context: StrategyContext) -> list[SignalEvent]:
        sym = "BTC/USDT"
        ind = context.indicators(sym)
        if ind.empty:
            return []
        fut = ind["future_close"].iloc[-1]
        if pd.notna(fut) and fut > context.current_candles[sym].close and not context.has_position(sym):
            return [SignalEvent(timestamp=context.current_time, symbol=sym, direction=SignalDirection.LONG)]
        return []


def test_lookahead_bias_detector_passes_clean_and_catches_leaky(
    base_spot_config: AppConfig, btc_df: pd.DataFrame
) -> None:
    clean_audit = detect_lookahead_bias(config=base_spot_config, market_data={"BTC/USDT": btc_df})
    assert clean_audit["lookahead_detected"] is False
    assert clean_audit["fills_prefix_invariant"] is True
    assert clean_audit["indicators_prefix_invariant"] is True

    # Now test a deliberately leaky strategy by registering temporarily
    from backtestkripto.strategies.base import StrategyRegistry

    StrategyRegistry.register(_LeakyFutureStrategy)
    leaky_dict = base_spot_config.model_dump(mode="python")
    leaky_dict["strategy"]["name"] = "leaky_future"
    leaky_cfg = AppConfig.model_validate(leaky_dict)
    leaky_audit = detect_lookahead_bias(config=leaky_cfg, market_data={"BTC/USDT": btc_df})
    assert leaky_audit["lookahead_detected"] is True


class _SpamEntryStrategy(Strategy):
    name = "spam_entry"

    def on_bar(self, context: StrategyContext) -> list[SignalEvent]:
        return [
            SignalEvent(
                timestamp=context.current_time,
                symbol="BTC/USDT",
                direction=SignalDirection.LONG,
                quantity_override=1.0,
            )
        ]


def test_signal_fills_on_next_bar_open_and_risk_limits_enforced(tmp_path) -> None:
    t0 = datetime(2024, 1, 1, tzinfo=UTC)
    bars = [
        (100, 102, 99, 101),   # bar 0: signal generated at close=101
        (105, 106, 104, 105),  # bar 1: fills at open=105 (NOT bar 0 close=101!)
        (105, 106, 80, 82),    # bar 2: big drawdown > 10% -> drawdown circuit breaker trips
        (82, 85, 81, 84),      # bar 3: further entries rejected by risk manager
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
                "name": "Risk Enforcement",
                "exchange": "binance",
                "market_type": "spot",
                "symbol": "BTC/USDT",
                "timeframe": "1h",
                "start_date": "2024-01-01",
                "end_date": "2024-01-02",
                "initial_capital": 500.0,
                "db_path": str(tmp_path / "risk.db"),
            },
            "execution": {"fee_rate": 0.0, "slippage_bps": 0.0},
            "risk": {
                "max_open_positions": 1,
                "max_drawdown": 0.04,
                "max_portfolio_exposure": 1.0,
                "max_leverage": 1.0,
            },
            "strategy": {"name": "ema_crossover"},
        }
    )

    res = BacktestEngine(cfg, strategy=_SpamEntryStrategy()).run({"BTC/USDT": df})
    # First fill must occur on bar 1 at open=105, never bar 0 close=101
    assert len(res.fills) == 1
    assert res.fills[0].timestamp == t0 + timedelta(hours=1)
    assert res.fills[0].price == 105.0
    # Risk rejections logged when max_open_positions / drawdown limit hit
    risk_rejects = [e for e in res.execution_logs if e.event_type == "RISK_REJECTED"]
    assert len(risk_rejects) >= 2
