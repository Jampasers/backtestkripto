"""Event-driven cryptocurrency backtesting engine with strict anti-lookahead guarantees."""

from __future__ import annotations

import itertools
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

import numpy as np
import pandas as pd

from backtestkripto.__version__ import __version__
from backtestkripto.analytics.benchmark import (
    compare_with_benchmark,
    compute_buy_and_hold_benchmark,
)
from backtestkripto.analytics.metrics import compute_performance_metrics
from backtestkripto.config.schema import AppConfig
from backtestkripto.core.enums import (
    MarginMode,
    MarketType,
    OrderStatus,
    PositionSide,
    Side,
    SignalDirection,
)
from backtestkripto.core.events import SignalEvent
from backtestkripto.core.models import (
    Candle,
    EquitySnapshot,
    ExecutionLogEntry,
    Fill,
    Order,
    Position,
    Trade,
)
from backtestkripto.data.normalizer import normalize_ohlcv_dataframe
from backtestkripto.data.storage import compute_dataset_fingerprint
from backtestkripto.data.validator import DataIntegrityReport, validate_ohlcv
from backtestkripto.execution.margin import MarginModel
from backtestkripto.execution.simulator import ExecutionSimulator
from backtestkripto.portfolio.manager import PortfolioManager
from backtestkripto.risk.controls import RiskManager
from backtestkripto.risk.sizing import compute_position_size
from backtestkripto.strategies.base import Strategy, StrategyContext, StrategyRegistry
from backtestkripto.utils.timeframes import (
    periods_per_year,
    timeframe_to_pandas_freq,
    timeframe_to_timedelta,
)


@dataclass
class BacktestResult:
    """Complete reproducible output of a backtest run."""

    run_id: str
    created_at: datetime
    config: AppConfig
    strategy_name: str
    strategy_version: str
    software_version: str
    seed: int
    dataset_fingerprints: dict[str, str]
    validation_reports: dict[str, DataIntegrityReport]
    metrics: dict[str, Any]
    benchmark: dict[str, Any]
    benchmark_comparison: dict[str, Any]
    trades: list[Trade]
    fills: list[Fill]
    orders: list[Order]
    equity_curve: list[EquitySnapshot]
    execution_logs: list[ExecutionLogEntry]
    open_positions_at_end: list[Position] = field(default_factory=list)
    market_data: dict[str, pd.DataFrame] = field(default_factory=dict)
    indicator_data: dict[str, pd.DataFrame] = field(default_factory=dict)


def _resample_higher_timeframe(df: pd.DataFrame, target_tf: str) -> pd.DataFrame:
    """Resample base OHLCV DataFrame into a higher timeframe with explicit bar close timestamps."""
    if df.empty:
        return df.copy()
    freq = timeframe_to_pandas_freq(target_tf)
    indexed = df.set_index("timestamp")
    agg = indexed.resample(freq, label="left", closed="left").agg(
        {
            "open": "first",
            "high": "max",
            "low": "min",
            "close": "last",
            "volume": "sum",
        }
    )
    agg = agg.dropna(subset=["open", "high", "low", "close"]).reset_index()
    agg["close_timestamp"] = agg["timestamp"] + pd.Timedelta(timeframe_to_timedelta(target_tf))
    return agg


class BacktestEngine:
    """Production-grade event-driven backtesting engine."""

    def __init__(
        self,
        config: AppConfig,
        strategy: Strategy | None = None,
    ) -> None:
        self.config = config
        self.strategy = strategy or StrategyRegistry.create(
            config.strategy.name,
            parameters=config.strategy.parameters,
            mode=config.strategy.mode,
        )
        self.simulator = ExecutionSimulator(config.execution)
        self.margin_model = MarginModel(
            margin_mode=config.execution.margin_mode,
            leverage=config.execution.leverage,
            maintenance_margin_rate=config.execution.maintenance_margin_rate,
        )
        self.portfolio = PortfolioManager(
            initial_capital=config.backtest.initial_capital,
            maintenance_margin_rate=config.execution.maintenance_margin_rate,
        )
        self.risk_manager = RiskManager(config.risk)
        self._order_seq = itertools.count(1)
        self._active_orders: list[Order] = []
        self._all_orders: list[Order] = []

    def _next_order_id(self) -> str:
        return f"ORD-{next(self._order_seq):06d}"

    def _update_trailing_and_breakeven(self, position: Position, candle: Candle) -> None:
        """Update trailing stop and break-even stop after bar closes (effective next bar)."""
        if not position.is_open:
            return
        position.highest_price = max(position.highest_price, candle.high)
        position.lowest_price = min(position.lowest_price, candle.low)

        # 1. Break-even stop promotion
        if (
            not position.break_even_activated
            and position.break_even_trigger_r is not None
            and position.initial_stop_loss is not None
        ):
            r_dist = abs(position.entry_price - position.initial_stop_loss)
            if r_dist > 1e-12:
                trigger_dist = position.break_even_trigger_r * r_dist
                if position.side == PositionSide.LONG:
                    if position.highest_price >= position.entry_price + trigger_dist:
                        be_price = position.entry_price * (1.0 + position.break_even_offset_pct)
                        if position.stop_loss is None or be_price > position.stop_loss:
                            position.stop_loss = be_price
                        position.break_even_activated = True
                else:
                    if position.lowest_price <= position.entry_price - trigger_dist:
                        be_price = position.entry_price * (1.0 - position.break_even_offset_pct)
                        if position.stop_loss is None or be_price < position.stop_loss:
                            position.stop_loss = be_price
                        position.break_even_activated = True

        # 2. Trailing stop tightening
        trail_dist: float | None = None
        if position.trailing_stop_distance is not None and position.trailing_stop_distance > 0:
            trail_dist = position.trailing_stop_distance
        elif position.trailing_stop_pct is not None and position.trailing_stop_pct > 0:
            ref = position.highest_price if position.side == PositionSide.LONG else position.lowest_price
            trail_dist = ref * position.trailing_stop_pct

        if trail_dist is not None:
            if position.side == PositionSide.LONG:
                candidate = position.highest_price - trail_dist
                if position.stop_loss is None or candidate > position.stop_loss:
                    position.stop_loss = candidate
            else:
                candidate = position.lowest_price + trail_dist
                if position.stop_loss is None or candidate < position.stop_loss:
                    position.stop_loss = candidate

    def _queue_signal_orders(
        self,
        signals: list[SignalEvent],
        current_candles: dict[str, Candle],
        indicator_slices: dict[str, pd.DataFrame],
        history_slices: dict[str, pd.DataFrame],
        mark_prices: dict[str, float],
        return_history: dict[str, pd.Series],
    ) -> list[Order]:
        """Convert strategy signals into validated orders queued for execution."""
        created: list[Order] = []
        tf_delta = timeframe_to_timedelta(self.config.backtest.timeframe)
        equity = self.portfolio.compute_equity(mark_prices)

        for sig in signals:
            candle = current_candles.get(sig.symbol)
            if candle is None:
                continue

            # Exit signals (always allowed even if risk manager halted new entries)
            if sig.direction in (
                SignalDirection.EXIT_LONG,
                SignalDirection.EXIT_SHORT,
                SignalDirection.FLAT,
            ):
                matching = self.portfolio.open_positions(sig.symbol)
                for pos in matching:
                    if sig.direction == SignalDirection.EXIT_LONG and pos.side != PositionSide.LONG:
                        continue
                    if sig.direction == SignalDirection.EXIT_SHORT and pos.side != PositionSide.SHORT:
                        continue
                    frac = sig.size_fraction if sig.size_fraction is not None else 1.0
                    frac = min(1.0, max(0.0, frac))
                    qty = pos.quantity * frac
                    if qty <= 1e-12:
                        continue
                    exit_side = Side.SELL if pos.side == PositionSide.LONG else Side.BUY
                    order = Order(
                        order_id=self._next_order_id(),
                        symbol=sig.symbol,
                        side=exit_side,
                        order_type=sig.order_type,
                        quantity=qty,
                        created_at=sig.timestamp,
                        price=sig.limit_price,
                        stop_price=sig.stop_price,
                        expires_at=(
                            sig.timestamp + tf_delta * sig.expires_in_bars
                            if sig.expires_in_bars is not None
                            else None
                        ),
                        reduce_only=True,
                        position_id=pos.position_id,
                        leverage=pos.leverage,
                        margin_mode=pos.margin_mode,
                        tag=sig.tag or "signal_exit",
                    )
                    self._active_orders.append(order)
                    self._all_orders.append(order)
                    created.append(order)
                continue

            # Entry signals
            if sig.direction not in (SignalDirection.LONG, SignalDirection.SHORT):
                continue
            if (
                sig.direction == SignalDirection.SHORT
                and self.config.backtest.market_type == MarketType.SPOT
            ):
                self.portfolio.log_event(
                    sig.timestamp,
                    "ORDER_REJECTED",
                    sig.symbol,
                    "Short entry rejected on spot market.",
                )
                continue

            entry_ref_price = sig.limit_price or sig.stop_price or candle.close
            ind_df = indicator_slices.get(sig.symbol)
            atr_val: float | None = None
            if ind_df is not None and "atr" in ind_df.columns and not ind_df.empty:
                raw_atr = float(ind_df["atr"].iloc[-1])
                if np.isfinite(raw_atr) and raw_atr > 0:
                    atr_val = raw_atr

            realized_vol: float | None = None
            hist_df = history_slices.get(sig.symbol)
            if hist_df is not None and len(hist_df) >= 21:
                rets = hist_df["close"].pct_change().dropna().iloc[-20:]
                if len(rets) >= 5:
                    realized_vol = float(rets.std(ddof=1)) * float(
                        np.sqrt(periods_per_year(self.config.backtest.timeframe))
                    )

            proposed_qty = compute_position_size(
                config=self.config.risk,
                equity=equity,
                available_cash=self.portfolio.cash,
                entry_price=entry_ref_price,
                stop_loss=sig.stop_loss,
                atr_value=atr_val,
                realized_volatility=realized_vol,
                leverage=self.config.execution.leverage,
                fee_rate=self.simulator.fee_model.taker_fee,
                quantity_override=sig.quantity_override,
            )

            decision = self.risk_manager.check_entry_order(
                symbol=sig.symbol,
                quantity=proposed_qty,
                entry_price=entry_ref_price,
                stop_loss=sig.stop_loss,
                leverage=self.config.execution.leverage,
                equity=equity,
                peak_equity=self.portfolio.peak_equity,
                open_positions=self.portfolio.open_positions(),
                mark_prices=mark_prices,
                consecutive_losses=self.portfolio.consecutive_losses,
                return_history=return_history,
            )

            if not decision.approved or decision.adjusted_quantity is None:
                self.portfolio.log_event(
                    sig.timestamp,
                    "RISK_REJECTED",
                    sig.symbol,
                    decision.reason,
                )
                continue

            order_side = Side.BUY if sig.direction == SignalDirection.LONG else Side.SELL
            order = Order(
                order_id=self._next_order_id(),
                symbol=sig.symbol,
                side=order_side,
                order_type=sig.order_type,
                quantity=decision.adjusted_quantity,
                created_at=sig.timestamp,
                price=sig.limit_price,
                stop_price=sig.stop_price,
                expires_at=(
                    sig.timestamp + tf_delta * sig.expires_in_bars
                    if sig.expires_in_bars is not None
                    else None
                ),
                reduce_only=False,
                stop_loss=sig.stop_loss,
                take_profit=sig.take_profit,
                trailing_stop_pct=sig.trailing_stop_pct,
                trailing_stop_atr=sig.trailing_stop_atr,
                break_even_trigger_r=sig.break_even_trigger_r,
                break_even_offset_pct=sig.break_even_offset_pct,
                leverage=self.config.execution.leverage,
                margin_mode=self.config.execution.margin_mode,
                tag=sig.tag or "signal_entry",
            )
            self._active_orders.append(order)
            self._all_orders.append(order)
            created.append(order)
        return created

    def _process_orders_for_bar(
        self,
        orders: list[Order],
        current_candles: dict[str, Candle],
        *,
        use_close_as_open: bool = False,
    ) -> None:
        """Execute eligible orders against the current bar's candles."""
        remaining_active: list[Order] = []
        for order in orders:
            candle = current_candles.get(order.symbol)
            if candle is None:
                if order.is_active:
                    remaining_active.append(order)
                continue

            eval_candle = candle
            if use_close_as_open:
                eval_candle = Candle(
                    timestamp=candle.timestamp,
                    symbol=candle.symbol,
                    timeframe=candle.timeframe,
                    open=candle.close,
                    high=candle.close,
                    low=candle.close,
                    close=candle.close,
                    volume=candle.volume,
                )

            fill = self.simulator.try_execute_order(order, eval_candle, self.portfolio.cash)
            if fill is not None:
                if order.reduce_only:
                    pos = (
                        self.portfolio.positions.get(order.position_id)
                        if order.position_id
                        else None
                    )
                    if pos is None:
                        matches = self.portfolio.open_positions(order.symbol)
                        pos = matches[0] if matches else None
                    if pos is not None and pos.is_open:
                        self.portfolio.close_position_from_fill(
                            pos, fill, exit_reason=order.tag or "signal_exit"
                        )
                else:
                    self.portfolio.open_position_from_fill(fill, order)
            elif order.status == OrderStatus.REJECTED:
                self.portfolio.log_event(
                    candle.timestamp,
                    "ORDER_REJECTED",
                    order.symbol,
                    order.reject_reason or "Order rejected",
                    {"order_id": order.order_id},
                )

            if order.is_active:
                remaining_active.append(order)

        if orders is self._active_orders:
            self._active_orders = remaining_active
        else:
            # Merge back any still-active orders from a subset pass
            for o in remaining_active:
                if o not in self._active_orders:
                    self._active_orders.append(o)

    def run(
        self,
        market_data: dict[str, pd.DataFrame],
        *,
        benchmark_data: pd.DataFrame | None = None,
        run_id: str | None = None,
    ) -> BacktestResult:
        """Execute the full event-driven historical backtest."""
        np.random.seed(self.config.backtest.seed)
        resolved_run_id = run_id or f"run_{datetime.now(UTC).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"

        # 1. Normalize, validate, fingerprint, and precompute causal indicators
        normalized_data: dict[str, pd.DataFrame] = {}
        fingerprints: dict[str, str] = {}
        validation_reports: dict[str, DataIntegrityReport] = {}
        indicators_full: dict[str, pd.DataFrame] = {}
        higher_tf_full: dict[tuple[str, str], pd.DataFrame] = {}

        symbols = list(market_data.keys())
        self.strategy.initialize(symbols, self.config.backtest.timeframe)

        for sym, raw_df in market_data.items():
            df = normalize_ohlcv_dataframe(raw_df)
            report = validate_ohlcv(
                df,
                symbol=sym,
                timeframe=self.config.backtest.timeframe,
                raise_on_error=self.config.backtest.strict_data_validation,
            )
            validation_reports[sym] = report
            normalized_data[sym] = df
            fingerprints[sym] = compute_dataset_fingerprint(df)
            indicators_full[sym] = self.strategy.compute_indicators(sym, df)
            for htf in self.config.backtest.higher_timeframes:
                higher_tf_full[(sym, htf)] = _resample_higher_timeframe(df, htf)

        # Build synchronized master timeline across all symbols
        all_ts_sets = [
            set(df["timestamp"].tolist()) for df in normalized_data.values() if not df.empty
        ]
        if not all_ts_sets:
            raise ValueError("No market data rows available to backtest.")
        master_timeline = sorted(set().union(*all_ts_sets))

        # Index timestamp -> row position per symbol for O(1) lookup
        ts_to_idx: dict[str, dict[pd.Timestamp, int]] = {}
        for sym, df in normalized_data.items():
            ts_to_idx[sym] = {ts: i for i, ts in enumerate(df["timestamp"].tolist())}

        # Precompute close-to-close return series per symbol for correlation risk checks
        returns_full: dict[str, pd.Series] = {
            sym: df.set_index("timestamp")["close"].pct_change()
            for sym, df in normalized_data.items()
        }

        last_known_prices: dict[str, float] = {}
        last_symbol_idx: dict[str, int] = {}

        # 2. Event-driven bar-by-bar simulation loop
        for bar_i, ts_pd in enumerate(master_timeline):
            ts_dt = ts_pd.to_pydatetime()
            current_candles: dict[str, Candle] = {}

            for sym, df in normalized_data.items():
                row_idx = ts_to_idx[sym].get(ts_pd)
                if row_idx is None:
                    continue
                last_symbol_idx[sym] = row_idx
                row = df.iloc[row_idx]
                candle = Candle(
                    timestamp=ts_dt,
                    symbol=sym,
                    timeframe=self.config.backtest.timeframe,
                    open=float(row["open"]),
                    high=float(row["high"]),
                    low=float(row["low"]),
                    close=float(row["close"]),
                    volume=float(row["volume"]),
                    funding_rate=(
                        float(row["funding_rate"])
                        if "funding_rate" in df.columns and pd.notna(row["funding_rate"])
                        else None
                    ),
                    open_interest=(
                        float(row["open_interest"])
                        if "open_interest" in df.columns and pd.notna(row["open_interest"])
                        else None
                    ),
                    mark_price=(
                        float(row["mark_price"])
                        if "mark_price" in df.columns and pd.notna(row["mark_price"])
                        else None
                    ),
                    index_price=(
                        float(row["index_price"])
                        if "index_price" in df.columns and pd.notna(row["index_price"])
                        else None
                    ),
                )
                current_candles[sym] = candle
                last_known_prices[sym] = candle.mark_price or candle.close

            # Step A: Execute active orders queued from prior bars (prevents look-ahead bias)
            self._process_orders_for_bar(self._active_orders, current_candles)

            # Step B: Futures liquidation checks (isolated & cross)
            if self.config.backtest.market_type in (MarketType.FUTURES, MarketType.PERPETUAL):
                # Isolated per-position liquidation
                for pos in list(self.portfolio.open_positions()):
                    c = current_candles.get(pos.symbol)
                    if c is None:
                        continue
                    liq_px = self.margin_model.check_isolated_liquidation(pos, c)
                    if liq_px is not None:
                        liq_comm = self.simulator.fee_model.calculate(
                            pos.quantity * liq_px, is_maker=False
                        )
                        self.portfolio.liquidate_position(pos, liq_px, ts_dt, commission=liq_comm)

                # Cross-margin portfolio liquidation
                if (
                    self.config.execution.margin_mode == MarginMode.CROSS
                    and self.margin_model.check_cross_liquidation(
                        self.portfolio.cash,
                        self.portfolio.open_positions(),
                        current_candles,
                    )
                ):
                    for pos in list(self.portfolio.open_positions()):
                        c = current_candles.get(pos.symbol)
                        liq_px = (
                            (c.low if pos.side == PositionSide.LONG else c.high)
                            if c is not None
                            else pos.entry_price
                        )
                        liq_comm = self.simulator.fee_model.calculate(
                            pos.quantity * liq_px, is_maker=False
                        )
                        self.portfolio.liquidate_position(pos, liq_px, ts_dt, commission=liq_comm)

            # Step C: Intrabar SL / TP evaluation, then trailing & break-even updates for next bar
            for pos in list(self.portfolio.open_positions()):
                c = current_candles.get(pos.symbol)
                if c is None:
                    continue
                hit = self.simulator.evaluate_position_stops(pos, c)
                if hit is not None:
                    exit_fill = self.simulator.create_stop_exit_fill(
                        pos, hit, c, order_id=self._next_order_id()
                    )
                    self.portfolio.close_position_from_fill(pos, exit_fill, exit_reason=hit.reason)
                else:
                    self._update_trailing_and_breakeven(pos, c)

            # Step D: Futures funding rate settlement
            if self.config.backtest.market_type in (MarketType.FUTURES, MarketType.PERPETUAL):
                interval_h = self.config.execution.funding_interval_hours
                is_funding_hour = ts_dt.minute == 0 and ts_dt.second == 0 and (ts_dt.hour % interval_h == 0)
                for pos in list(self.portfolio.open_positions()):
                    c = current_candles.get(pos.symbol)
                    if c is None:
                        continue
                    rate = c.funding_rate if c.funding_rate is not None else (
                        self.config.execution.default_funding_rate if is_funding_hour else 0.0
                    )
                    if rate != 0.0:
                        mark = c.mark_price or c.close
                        payment = self.margin_model.funding_payment(pos, mark, rate)
                        self.portfolio.apply_funding(pos, payment, ts_dt, rate)

            # Step E: Record equity snapshot and update risk manager state
            snap = self.portfolio.record_snapshot(ts_dt, current_candles)
            self.risk_manager.on_bar_start(ts_dt, snap.equity, self.portfolio.peak_equity)

            # Step F: Build strictly causal StrategyContext (truncated at current bar index)
            history_slices: dict[str, pd.DataFrame] = {}
            indicator_slices: dict[str, pd.DataFrame] = {}
            htf_slices: dict[tuple[str, str], pd.DataFrame] = {}
            return_slices: dict[str, pd.Series] = {}

            for sym, df in normalized_data.items():
                idx = last_symbol_idx.get(sym)
                if idx is None:
                    continue
                history_slices[sym] = df.iloc[: idx + 1]
                indicator_slices[sym] = indicators_full[sym].iloc[: idx + 1]
                return_slices[sym] = returns_full[sym].iloc[: idx + 1].tail(120)
                for htf in self.config.backtest.higher_timeframes:
                    htf_df = higher_tf_full[(sym, htf)]
                    if not htf_df.empty:
                        htf_slices[(sym, htf)] = htf_df[htf_df["close_timestamp"] <= ts_pd]
                    else:
                        htf_slices[(sym, htf)] = htf_df

            ctx = StrategyContext(
                current_time=ts_dt,
                bar_index=bar_i,
                current_candles=current_candles,
                history_frames=history_slices,
                indicator_frames=indicator_slices,
                higher_tf_frames=htf_slices,
                open_positions=self.portfolio.open_positions(),
                equity=snap.equity,
                cash=self.portfolio.cash,
            )

            # Step G: Collect management + entry/exit signals
            signals: list[SignalEvent] = []
            signals.extend(self.strategy.manage_positions(ctx))
            signals.extend(self.strategy.on_bar(ctx))

            if signals:
                new_orders = self._queue_signal_orders(
                    signals,
                    current_candles,
                    indicator_slices,
                    history_slices,
                    last_known_prices,
                    return_slices,
                )
                # Explicit opt-in for same-bar close execution (off by default to prevent look-ahead)
                if (
                    self.config.execution.allow_same_bar_close_fill
                    and not self.config.execution.fill_on_next_open
                    and new_orders
                ):
                    self._process_orders_for_bar(
                        new_orders, current_candles, use_close_as_open=True
                    )
                    self._active_orders = [o for o in self._active_orders if o.is_active]

        # 3. Compute metrics and benchmark comparison
        metrics = compute_performance_metrics(
            equity_curve=self.portfolio.equity_curve,
            trades=self.portfolio.trades,
            initial_capital=self.config.backtest.initial_capital,
            timeframe=self.config.backtest.timeframe,
            risk_free_rate=self.config.backtest.risk_free_rate,
        )

        bench_sym = self.config.backtest.benchmark_symbol or symbols[0]
        bench_df = benchmark_data if benchmark_data is not None else normalized_data.get(bench_sym)
        benchmark: dict[str, Any] = {}
        bench_comp: dict[str, Any] = {}
        if bench_df is not None and not bench_df.empty:
            benchmark = compute_buy_and_hold_benchmark(
                df=bench_df,
                symbol=bench_sym,
                initial_capital=self.config.backtest.initial_capital,
                timeframe=self.config.backtest.timeframe,
                fee_rate=self.simulator.fee_model.taker_fee,
                risk_free_rate=self.config.backtest.risk_free_rate,
            )
            bench_comp = compare_with_benchmark(
                self.portfolio.equity_curve,
                benchmark,
                self.config.backtest.timeframe,
            )

        return BacktestResult(
            run_id=resolved_run_id,
            created_at=datetime.now(UTC),
            config=self.config,
            strategy_name=self.strategy.name,
            strategy_version=self.strategy.version,
            software_version=__version__,
            seed=self.config.backtest.seed,
            dataset_fingerprints=fingerprints,
            validation_reports=validation_reports,
            metrics=metrics,
            benchmark=benchmark,
            benchmark_comparison=bench_comp,
            trades=self.portfolio.trades,
            fills=self.portfolio.fills,
            orders=self._all_orders,
            equity_curve=self.portfolio.equity_curve,
            execution_logs=self.portfolio.execution_logs,
            open_positions_at_end=self.portfolio.open_positions(),
            market_data=normalized_data,
            indicator_data=indicators_full,
        )
