"""Portfolio accounting, multi-position tracking, PnL, funding, and equity curves."""

from __future__ import annotations

import itertools
from datetime import datetime

from backtestkripto.core.enums import MarginMode, PositionSide, Side
from backtestkripto.core.models import (
    Candle,
    EquitySnapshot,
    ExecutionLogEntry,
    Fill,
    Order,
    Position,
    Trade,
)


class PortfolioManager:
    """Maintains cash, margin, open/closed positions, realized/unrealized PnL, and trade ledger."""

    def __init__(
        self,
        initial_capital: float,
        maintenance_margin_rate: float = 0.005,
    ) -> None:
        self.initial_capital = float(initial_capital)
        self.cash = float(initial_capital)
        self.maintenance_margin_rate = maintenance_margin_rate
        self.realized_pnl = 0.0
        self.peak_equity = float(initial_capital)
        self.consecutive_losses = 0

        self.positions: dict[str, Position] = {}
        self.closed_positions: list[Position] = []
        self.fills: list[Fill] = []
        self.trades: list[Trade] = []
        self.equity_curve: list[EquitySnapshot] = []
        self.execution_logs: list[ExecutionLogEntry] = []

        self._pos_seq = itertools.count(1)
        self._trade_seq = itertools.count(1)

    def _next_pos_id(self) -> str:
        return f"POS-{next(self._pos_seq):06d}"

    def _next_trade_id(self) -> str:
        return f"TRD-{next(self._trade_seq):06d}"

    def open_positions(self, symbol: str | None = None) -> list[Position]:
        if symbol is None:
            return [p for p in self.positions.values() if p.is_open]
        return [p for p in self.positions.values() if p.is_open and p.symbol == symbol]

    def log_event(
        self,
        timestamp: datetime,
        event_type: str,
        symbol: str,
        message: str,
        details: dict[str, object] | None = None,
    ) -> None:
        self.execution_logs.append(
            ExecutionLogEntry(
                timestamp=timestamp,
                event_type=event_type,
                symbol=symbol,
                message=message,
                details=details or {},
            )
        )

    def open_position_from_fill(self, fill: Fill, order: Order) -> Position:
        """Open a new position (or scale an existing partial fill for the same order)."""
        self.fills.append(fill)
        margin_locked = (fill.quantity * fill.price) / max(1.0, order.leverage)
        self.cash -= margin_locked + fill.commission

        # If this order already created a position (partial fill continuation), average into it
        if order.position_id and order.position_id in self.positions:
            pos = self.positions[order.position_id]
            new_qty = pos.quantity + fill.quantity
            pos.entry_price = (pos.entry_price * pos.quantity + fill.price * fill.quantity) / new_qty
            pos.quantity = new_qty
            pos.initial_margin += margin_locked
            pos.total_commission += fill.commission
            pos.metadata["entry_slippage"] = (
                float(pos.metadata.get("entry_slippage", 0.0)) + fill.slippage_cost
            )
            return pos

        pos_side = PositionSide.LONG if fill.side == Side.BUY else PositionSide.SHORT
        pos_id = self._next_pos_id()
        order.position_id = pos_id
        fill.position_id = pos_id

        pos = Position(
            position_id=pos_id,
            symbol=fill.symbol,
            side=pos_side,
            quantity=fill.quantity,
            entry_price=fill.price,
            opened_at=fill.timestamp,
            leverage=order.leverage,
            margin_mode=order.margin_mode,
            initial_margin=margin_locked,
            maintenance_margin_rate=self.maintenance_margin_rate,
            stop_loss=order.stop_loss,
            take_profit=order.take_profit,
            trailing_stop_pct=order.trailing_stop_pct,
            trailing_stop_distance=order.trailing_stop_atr,
            break_even_trigger_r=order.break_even_trigger_r,
            break_even_offset_pct=order.break_even_offset_pct,
            total_commission=fill.commission,
            metadata={"entry_slippage": fill.slippage_cost, "tag": order.tag},
        )
        self.positions[pos_id] = pos
        self.log_event(
            fill.timestamp,
            "POSITION_OPEN",
            fill.symbol,
            f"Opened {pos_side.value.upper()} {fill.quantity:.6f} @ {fill.price:.4f} (lev={order.leverage}x)",
            {"position_id": pos_id, "commission": fill.commission, "slippage": fill.slippage_cost},
        )
        return pos

    def close_position_from_fill(
        self,
        position: Position,
        fill: Fill,
        exit_reason: str = "signal",
    ) -> Trade:
        """Close all or part of an open position and record the realized Trade."""
        self.fills.append(fill)
        close_qty = min(position.quantity, fill.quantity)
        ratio = close_qty / max(position.quantity, 1e-15)
        is_partial = (position.quantity - close_qty) > 1e-12

        if position.side == PositionSide.LONG:
            gross_pnl = (fill.price - position.entry_price) * close_qty
        else:
            gross_pnl = (position.entry_price - fill.price) * close_qty

        released_margin = position.initial_margin * ratio
        entry_comm_share = position.total_commission * ratio
        funding_share = position.total_funding * ratio
        entry_slippage_share = float(position.metadata.get("entry_slippage", 0.0)) * ratio

        # Cash receives released margin + gross PnL - exit commission
        self.cash += released_margin + gross_pnl - fill.commission
        net_pnl = gross_pnl - entry_comm_share - fill.commission + funding_share
        self.realized_pnl += net_pnl

        if net_pnl < 0:
            self.consecutive_losses += 1
        elif net_pnl > 0:
            self.consecutive_losses = 0

        # R-multiple based on initial stop-loss distance if defined
        r_multiple: float | None = None
        if position.initial_stop_loss is not None:
            risk_per_unit = abs(position.entry_price - position.initial_stop_loss)
            initial_risk = risk_per_unit * close_qty
            if initial_risk > 1e-12:
                r_multiple = net_pnl / initial_risk

        denom_capital = max(released_margin, 1e-12)
        return_pct = net_pnl / denom_capital
        holding_seconds = max(0.0, (fill.timestamp - position.opened_at).total_seconds())

        trade = Trade(
            trade_id=self._next_trade_id(),
            position_id=position.position_id,
            symbol=position.symbol,
            side=position.side,
            entry_time=position.opened_at,
            exit_time=fill.timestamp,
            entry_price=position.entry_price,
            exit_price=fill.price,
            quantity=close_qty,
            gross_pnl=gross_pnl,
            commission=entry_comm_share + fill.commission,
            funding_pnl=funding_share,
            slippage_cost=entry_slippage_share + fill.slippage_cost,
            net_pnl=net_pnl,
            return_pct=return_pct,
            r_multiple=r_multiple,
            holding_seconds=holding_seconds,
            exit_reason=exit_reason,
            is_partial=is_partial,
            leverage=position.leverage,
        )
        self.trades.append(trade)

        # Update remaining position state
        position.quantity -= close_qty
        position.initial_margin -= released_margin
        position.total_commission -= entry_comm_share
        position.total_funding -= funding_share
        position.metadata["entry_slippage"] = (
            float(position.metadata.get("entry_slippage", 0.0)) - entry_slippage_share
        )
        position.closed_quantity += close_qty
        position.realized_pnl += net_pnl

        if not is_partial:
            position.quantity = 0.0
            position.initial_margin = 0.0
            position.exit_price = fill.price
            position.closed_at = fill.timestamp
            position.exit_reason = exit_reason
            self.closed_positions.append(position)
            self.positions.pop(position.position_id, None)

        self.log_event(
            fill.timestamp,
            "POSITION_PARTIAL_CLOSE" if is_partial else "POSITION_CLOSE",
            position.symbol,
            f"Closed {close_qty:.6f} @ {fill.price:.4f} ({exit_reason}) net_pnl={net_pnl:+.2f}",
            {"position_id": position.position_id, "trade_id": trade.trade_id, "net_pnl": net_pnl},
        )
        return trade

    def apply_funding(
        self,
        position: Position,
        payment: float,
        timestamp: datetime,
        funding_rate: float,
    ) -> None:
        """Apply realized funding payment to cash and position ledger."""
        if payment == 0.0:
            return
        self.cash += payment
        position.total_funding += payment
        self.log_event(
            timestamp,
            "FUNDING",
            position.symbol,
            f"Funding rate {funding_rate:.6f} -> payment {payment:+.4f}",
            {"position_id": position.position_id, "payment": payment},
        )

    def liquidate_position(
        self,
        position: Position,
        liquidation_price: float,
        timestamp: datetime,
        commission: float = 0.0,
    ) -> Trade:
        """Force-close a leveraged position due to margin liquidation."""
        exit_side = Side.SELL if position.side == PositionSide.LONG else Side.BUY
        fill = Fill(
            fill_id=f"LIQ-{position.position_id}",
            order_id=f"LIQ-{position.position_id}",
            symbol=position.symbol,
            side=exit_side,
            timestamp=timestamp,
            quantity=position.quantity,
            price=liquidation_price,
            commission=commission,
            slippage_cost=0.0,
            is_maker=False,
            position_id=position.position_id,
            tag="liquidation",
        )
        trade = self.close_position_from_fill(position, fill, exit_reason="liquidation")
        # Isolated liquidation cannot reduce free cash below zero beyond isolated margin
        if position.margin_mode == MarginMode.ISOLATED and self.cash < 0.0:
            self.cash = 0.0
        return trade

    def compute_equity(self, mark_prices: dict[str, float]) -> float:
        """Return total account equity at current mark prices."""
        equity = self.cash
        for pos in self.open_positions():
            price = mark_prices.get(pos.symbol, pos.entry_price)
            equity += pos.initial_margin + pos.unrealized_pnl(price)
        return equity

    def compute_exposures(self, mark_prices: dict[str, float]) -> tuple[float, float]:
        """Return (gross_exposure, net_exposure) in quote currency."""
        gross = 0.0
        net = 0.0
        for pos in self.open_positions():
            price = mark_prices.get(pos.symbol, pos.entry_price)
            notional = pos.quantity * price
            gross += notional
            net += notional if pos.side == PositionSide.LONG else -notional
        return gross, net

    def record_snapshot(
        self,
        timestamp: datetime,
        candles: dict[str, Candle],
    ) -> EquitySnapshot:
        """Record a point-in-time portfolio equity and drawdown snapshot."""
        mark_prices = {sym: c.mark_price or c.close for sym, c in candles.items()}
        open_pos = self.open_positions()
        unrealized = sum(
            p.unrealized_pnl(mark_prices.get(p.symbol, p.entry_price)) for p in open_pos
        )
        margin_used = sum(p.initial_margin for p in open_pos)
        equity = self.cash + margin_used + unrealized
        gross_exp, net_exp = self.compute_exposures(mark_prices)

        if equity > self.peak_equity:
            self.peak_equity = equity
        drawdown = self.peak_equity - equity
        drawdown_pct = drawdown / self.peak_equity if self.peak_equity > 0 else 0.0

        snap = EquitySnapshot(
            timestamp=timestamp,
            cash=self.cash,
            equity=equity,
            unrealized_pnl=unrealized,
            realized_pnl=self.realized_pnl,
            margin_used=margin_used,
            gross_exposure=gross_exp,
            net_exposure=net_exp,
            open_positions=len(open_pos),
            drawdown=drawdown,
            drawdown_pct=drawdown_pct,
        )
        self.equity_curve.append(snap)
        return snap
