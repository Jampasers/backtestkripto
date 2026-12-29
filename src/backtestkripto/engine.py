"""Next-bar event-driven backtesting engine with fees, slippage, stops, and risk limits."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from backtestkripto.config import AppConfig
from backtestkripto.data import normalize_ohlcv
from backtestkripto.metrics import compute_metrics
from backtestkripto.strategies import SignalFrame, generate_signals


@dataclass(slots=True)
class Position:
    symbol: str
    side: int
    quantity: float
    entry_price: float
    entry_time: pd.Timestamp
    entry_fee: float
    entry_notional: float
    stop_loss: float | None
    take_profit: float | None
    leverage: float
    funding_cashflow: float = 0.0


@dataclass(slots=True)
class BacktestResult:
    config: dict[str, Any]
    metrics: dict[str, Any]
    equity_curve: pd.DataFrame
    trades: pd.DataFrame
    orders: pd.DataFrame
    signals: dict[str, SignalFrame]

    def summary(self) -> dict[str, Any]:
        return {"metrics": self.metrics, "config": self.config}


class BacktestEngine:
    """Signals at completed candle close; market fills at the next available candle open."""

    def __init__(self, config: AppConfig):
        config.validate()
        self.config = config

    def run(self, market_data: dict[str, pd.DataFrame]) -> BacktestResult:
        if not market_data:
            raise ValueError("No market data provided")
        data = {symbol: normalize_ohlcv(frame) for symbol, frame in market_data.items()}
        missing = set(self.config.backtest.symbols) - set(data)
        if missing:
            raise ValueError(f"Missing configured symbols: {', '.join(sorted(missing))}")
        signals = {
            symbol: generate_signals(self.config.strategy.name, data[symbol], self.config.strategy.parameters)
            for symbol in self.config.backtest.symbols
        }
        fingerprints = {
            symbol: hashlib.sha256(pd.util.hash_pandas_object(frame, index=False).values.tobytes()).hexdigest()
            for symbol, frame in data.items()
        }
        timeline = sorted(set().union(*(set(data[s]["timestamp"]) for s in self.config.backtest.symbols)))
        indices = {s: {ts: i for i, ts in enumerate(data[s]["timestamp"])} for s in self.config.backtest.symbols}
        cash = float(self.config.backtest.initial_capital)
        positions: dict[str, Position] = {}
        pending: dict[str, tuple[int, float | None, float | None, pd.Timestamp, int]] = {}
        trade_rows: list[dict[str, Any]] = []
        order_rows: list[dict[str, Any]] = []
        equity_rows: list[dict[str, Any]] = []
        peak_equity = cash
        day_start_equity = cash
        current_day = None
        total_fees = 0.0
        total_slippage = 0.0
        total_funding = 0.0
        total_liquidations = 0
        daily_halted = False
        drawdown_halted = False
        last_marks: dict[str, float] = {}

        def mark_equity() -> float:
            value = cash
            for symbol, position in positions.items():
                mark = last_marks.get(symbol, position.entry_price)
                if self.config.backtest.market_type == "spot":
                    value += position.quantity * mark
                else:
                    value += position.side * position.quantity * (mark - position.entry_price)
            return float(value)

        def close_position(symbol: str, raw_price: float, timestamp: pd.Timestamp, reason: str) -> None:
            nonlocal cash, total_fees, total_slippage, total_liquidations
            position = positions.pop(symbol)
            exit_side = -position.side
            slip = self.config.execution.slippage_bps / 10_000.0
            exit_price = raw_price * (1 + slip if exit_side > 0 else 1 - slip)
            fee_rate = self.config.execution.taker_fee
            if reason == "liquidation":
                fee_rate += self.config.execution.liquidation_fee_rate
                total_liquidations += 1
            exit_fee = abs(exit_price * position.quantity) * fee_rate
            gross = position.side * (exit_price - position.entry_price) * position.quantity
            if self.config.backtest.market_type == "spot":
                cash += position.quantity * exit_price
            else:
                cash += gross
            cash -= exit_fee
            net = gross - position.entry_fee - exit_fee + position.funding_cashflow
            total_fees += exit_fee
            total_slippage += abs(exit_price - raw_price) * position.quantity
            trade_rows.append({
                "symbol": symbol,
                "side": "long" if position.side > 0 else "short",
                "entry_time": position.entry_time,
                "exit_time": timestamp,
                "entry_price": position.entry_price,
                "exit_price": exit_price,
                "quantity": position.quantity,
                "gross_pnl": gross,
                "entry_fee": position.entry_fee,
                "exit_fee": exit_fee,
                "funding_cashflow": position.funding_cashflow,
                "net_pnl": net,
                "return_pct": net / position.entry_notional * 100 if position.entry_notional else 0.0,
                "reason": reason,
            })
            order_rows.append({
                "timestamp": timestamp, "symbol": symbol, "action": "close",
                "side": "buy" if exit_side > 0 else "sell", "price": exit_price,
                "quantity": position.quantity, "fee": exit_fee, "reason": reason,
            })

        previous_timestamp: pd.Timestamp | None = None
        for timestamp in timeline:
            current_rows: dict[str, pd.Series] = {}
            for symbol in self.config.backtest.symbols:
                row_index = indices[symbol].get(timestamp)
                if row_index is not None:
                    current_rows[symbol] = data[symbol].iloc[row_index]

            # Risk and sizing at this point may observe the current open, never its future close.
            for symbol, row in current_rows.items():
                last_marks[symbol] = float(row["open"])
            equity_before = mark_equity()
            trading_day = timestamp.date()
            if current_day != trading_day:
                current_day, day_start_equity = trading_day, equity_before
                daily_halted = False
            if peak_equity > 0 and equity_before <= peak_equity * (1 - self.config.risk.max_drawdown):
                drawdown_halted = True
            if day_start_equity > 0 and equity_before <= day_start_equity * (1 - self.config.risk.max_daily_loss):
                daily_halted = True
            halted = drawdown_halted or daily_halted

            # Funding boundaries are UTC 8-hour epoch boundaries. For coarse bars, count all boundaries crossed.
            funding_events = 0
            if self.config.backtest.market_type == "perpetual" and previous_timestamp is not None:
                eight_hours_ns = 8 * 60 * 60 * 1_000_000_000
                funding_events = int(timestamp.value // eight_hours_ns - previous_timestamp.value // eight_hours_ns)
            if funding_events > 0:
                for symbol, position in list(positions.items()):
                    row = current_rows.get(symbol)
                    funding_mark = float(row["open"]) if row is not None else last_marks.get(symbol, position.entry_price)
                    payment = (
                        -position.side * position.quantity * funding_mark
                        * self.config.execution.funding_rate_per_8h * funding_events
                    )
                    cash += payment
                    position.funding_cashflow += payment
                    total_funding += payment

            # Execute signals generated at the previous completed bar.
            for symbol, row in current_rows.items():
                if symbol not in pending:
                    continue
                direction, stop, take, signal_time, exit_signal = pending.pop(symbol)
                if direction == 0:
                    position = positions.get(symbol)
                    if position is not None and (
                        (exit_signal > 0 and position.side > 0)
                        or (exit_signal < 0 and position.side < 0)
                    ):
                        close_position(symbol, float(row["open"]), timestamp, "strategy_exit")
                    continue

                # A bearish signal in spot is an exit instruction, never a short-entry order.
                if self.config.backtest.market_type == "spot" and direction < 0:
                    position = positions.get(symbol)
                    if position is not None and position.side > 0:
                        close_position(symbol, float(row["open"]), timestamp, "bearish_signal_exit")
                    else:
                        order_rows.append({
                            "timestamp": timestamp,
                            "symbol": symbol,
                            "action": "ignore_signal",
                            "side": "sell",
                            "reason": "spot_short_signal_ignored",
                            "signal_time": signal_time,
                        })
                    continue

                if symbol in positions:
                    if positions[symbol].side == direction:
                        continue
                    close_position(symbol, float(row["open"]), timestamp, "signal_reversal")
                if halted or len(positions) >= self.config.risk.max_open_positions:
                    order_rows.append({"timestamp": timestamp, "symbol": symbol, "action": "reject", "reason": "risk_limit"})
                    continue
                reference = float(row["open"])
                stop_value = float(stop) if stop is not None and np.isfinite(stop) else None
                risk_distance = abs(reference - stop_value) if stop_value is not None else 0.0
                equity = mark_equity()
                if risk_distance > max(reference * 0.0001, 1e-12):
                    notional = equity * self.config.risk.risk_per_trade * reference / risk_distance
                else:
                    notional = equity * self.config.risk.max_position_pct
                per_position_cap = equity * self.config.risk.max_position_pct * self.config.risk.max_leverage
                used_exposure = sum(
                    p.quantity * last_marks.get(sym, p.entry_price) for sym, p in positions.items()
                )
                portfolio_cap = equity * self.config.risk.max_portfolio_exposure * self.config.risk.max_leverage
                notional = min(notional, per_position_cap, max(0.0, portfolio_cap - used_exposure))
                if self.config.backtest.market_type == "spot":
                    notional = min(notional, max(0.0, cash) / (1 + self.config.execution.taker_fee))
                if notional <= 0:
                    continue
                row_index = indices[symbol][timestamp]
                # The next candle's volume is unknown at its open. Use the last completed
                # candle as a causal liquidity proxy instead of leaking current-bar volume.
                reference_volume = (
                    float(data[symbol].iloc[row_index - 1]["volume"])
                    if row_index > 0 else 0.0
                )
                volume_cap = reference_volume * self.config.execution.max_volume_participation
                quantity = min(notional / reference, volume_cap)
                if quantity <= 0:
                    order_rows.append({
                        "timestamp": timestamp,
                        "symbol": symbol,
                        "action": "reject",
                        "reason": "no_prior_bar_volume",
                        "signal_time": signal_time,
                    })
                    continue
                slip = self.config.execution.slippage_bps / 10_000.0
                entry_price = reference * (1 + slip if direction > 0 else 1 - slip)
                fee = entry_price * quantity * self.config.execution.taker_fee
                entry_notional = entry_price * quantity
                if self.config.backtest.market_type == "spot":
                    if entry_notional + fee > cash:
                        continue
                    cash -= entry_notional + fee
                else:
                    cash -= fee
                total_fees += fee
                total_slippage += abs(entry_price - reference) * quantity
                effective_leverage = (
                    max(1.0, entry_notional / max(equity, 1e-12))
                    if self.config.backtest.market_type == "perpetual" else 1.0
                )
                positions[symbol] = Position(
                    symbol, direction, quantity, entry_price, timestamp, fee, entry_notional,
                    stop_value,
                    float(take) if take is not None and np.isfinite(take) else None,
                    effective_leverage,
                )
                order_rows.append({
                    "timestamp": timestamp, "symbol": symbol, "action": "open",
                    "side": "buy" if direction > 0 else "sell", "price": entry_price,
                    "quantity": quantity, "fee": fee, "signal_time": signal_time,
                    "reference_volume": reference_volume, "volume_cap": volume_cap,
                })

            # Stops/targets are evaluated intrabar. A same-bar collision uses the configured policy.
            for symbol, row in current_rows.items():
                position = positions.get(symbol)
                if position is None:
                    continue
                high, low, open_price = float(row["high"]), float(row["low"]), float(row["open"])
                if self.config.backtest.market_type == "perpetual" and position.leverage > 1:
                    distance = max(0.0, 1.0 / position.leverage - self.config.execution.maintenance_margin_rate)
                    liquidation_price = position.entry_price * (
                        1.0 - distance if position.side > 0 else 1.0 + distance
                    )
                    liquidated = low <= liquidation_price if position.side > 0 else high >= liquidation_price
                    if liquidated:
                        raw_liquidation = (
                            min(open_price, liquidation_price) if position.side > 0
                            else max(open_price, liquidation_price)
                        )
                        close_position(symbol, float(raw_liquidation), timestamp, "liquidation")
                        continue
                stop_hit = position.stop_loss is not None and (
                    low <= position.stop_loss if position.side > 0 else high >= position.stop_loss
                )
                take_hit = position.take_profit is not None and (
                    high >= position.take_profit if position.side > 0 else low <= position.take_profit
                )
                if stop_hit or take_hit:
                    if stop_hit and take_hit:
                        reason = "stop_loss" if self.config.execution.collision_policy == "conservative" else "take_profit"
                    else:
                        reason = "stop_loss" if stop_hit else "take_profit"
                    level = position.stop_loss if reason == "stop_loss" else position.take_profit
                    assert level is not None
                    if reason == "stop_loss":
                        raw_exit = min(open_price, level) if position.side > 0 else max(open_price, level)
                    else:
                        raw_exit = max(open_price, level) if position.side > 0 else min(open_price, level)
                    close_position(symbol, float(raw_exit), timestamp, reason)

            # Close is known only now. Mark equity and queue signals for the next bar.
            for symbol, row in current_rows.items():
                last_marks[symbol] = float(row["close"])
            equity = mark_equity()
            peak_equity = max(peak_equity, equity)
            equity_rows.append({
                "timestamp": timestamp, "equity": equity, "cash": cash,
                "open_positions": len(positions),
            })
            for symbol in self.config.backtest.symbols:
                row_index = indices[symbol].get(timestamp)
                if row_index is None:
                    continue
                signal = signals[symbol]
                direction = int(signal.direction.iloc[row_index])
                exit_signal = 0
                if signal.exit_long is not None and bool(signal.exit_long.iloc[row_index]):
                    exit_signal = 1
                if signal.exit_short is not None and bool(signal.exit_short.iloc[row_index]):
                    exit_signal = -1
                if direction != 0 or exit_signal != 0:
                    stop, take = signal.stop_loss.iloc[row_index], signal.take_profit.iloc[row_index]
                    pending[symbol] = (
                        direction,
                        None if pd.isna(stop) else float(stop),
                        None if pd.isna(take) else float(take),
                        timestamp,
                        exit_signal,
                    )
                else:
                    pending.pop(symbol, None)
            previous_timestamp = timestamp

        if self.config.backtest.liquidate_at_end:
            final_timestamp = timeline[-1]
            for symbol in list(positions):
                close_position(symbol, last_marks[symbol], final_timestamp, "end_of_test")
            if equity_rows:
                equity_rows[-1]["equity"] = cash
                equity_rows[-1]["cash"] = cash
                equity_rows[-1]["open_positions"] = 0

        equity_frame = pd.DataFrame(equity_rows)
        trades_frame = pd.DataFrame(trade_rows, columns=[
            "symbol", "side", "entry_time", "exit_time", "entry_price", "exit_price",
            "quantity", "gross_pnl", "entry_fee", "exit_fee", "funding_cashflow",
            "net_pnl", "return_pct", "reason",
        ])
        orders_frame = pd.DataFrame(order_rows)
        metrics = compute_metrics(
            equity_frame, trades_frame, self.config.backtest.initial_capital, self.config.backtest.timeframe
        )
        primary = data[self.config.backtest.symbols[0]]
        benchmark_return = float((primary.close.iloc[-1] / primary.close.iloc[0] - 1.0) * 100.0)
        metrics.update({
            "total_fees": total_fees,
            "estimated_slippage_cost": total_slippage,
            "net_funding_paid": -total_funding,
            "liquidations": total_liquidations,
            "buy_and_hold_return_pct": benchmark_return,
            "excess_return_vs_buy_hold_pct": float(metrics["total_return_pct"] - benchmark_return),
            "dataset_fingerprints": fingerprints,
            "dataset_rows": {symbol: len(frame) for symbol, frame in data.items()},
            "market_type": self.config.backtest.market_type,
            "strategy": self.config.strategy.name,
        })
        return BacktestResult(self.config.to_dict(), metrics, equity_frame, trades_frame, orders_frame, signals)
