"""Margin, funding payment, and liquidation calculations for spot and futures trading."""

from __future__ import annotations

from dataclasses import dataclass

from backtestkripto.core.enums import MarginMode, PositionSide
from backtestkripto.core.models import Candle, Position


@dataclass(frozen=True, slots=True)
class MarginModel:
    """Handles initial margin, maintenance margin, funding fees, and liquidation checks."""

    margin_mode: MarginMode = MarginMode.CASH
    leverage: float = 1.0
    maintenance_margin_rate: float = 0.005

    def initial_margin(self, notional: float, leverage: float | None = None) -> float:
        lev = leverage if leverage is not None else self.leverage
        return abs(notional) / max(1.0, lev)

    def maintenance_margin(self, notional: float) -> float:
        return abs(notional) * self.maintenance_margin_rate

    def funding_payment(
        self,
        position: Position,
        mark_price: float,
        funding_rate: float,
    ) -> float:
        """Return signed funding cash flow for the position.

        Positive funding_rate means longs pay shorts:
        - LONG receives -notional * funding_rate
        - SHORT receives +notional * funding_rate
        """
        if funding_rate == 0.0 or not position.is_open:
            return 0.0
        notional = position.quantity * mark_price
        if position.side == PositionSide.LONG:
            return -notional * funding_rate
        return notional * funding_rate

    def check_isolated_liquidation(self, position: Position, candle: Candle) -> float | None:
        """Return liquidation trigger price if isolated margin is breached within candle, else None."""
        if position.margin_mode != MarginMode.ISOLATED or position.leverage <= 1.0:
            return None
        liq_price = position.liquidation_price()
        if liq_price is None:
            return None
        if position.side == PositionSide.LONG and candle.low <= liq_price:
            return min(candle.open, liq_price) if candle.open < liq_price else liq_price
        if position.side == PositionSide.SHORT and candle.high >= liq_price:
            return max(candle.open, liq_price) if candle.open > liq_price else liq_price
        return None

    def check_cross_liquidation(
        self,
        cash: float,
        positions: list[Position],
        candles: dict[str, Candle],
    ) -> bool:
        """Return True if cross-margin portfolio equity drops below total maintenance margin."""
        if self.margin_mode != MarginMode.CROSS or not positions:
            return False
        total_mm = 0.0
        worst_equity = cash
        for pos in positions:
            candle = candles.get(pos.symbol)
            if candle is None or not pos.is_open:
                continue
            worst_price = candle.low if pos.side == PositionSide.LONG else candle.high
            worst_equity += pos.initial_margin + pos.unrealized_pnl(worst_price)
            total_mm += self.maintenance_margin(pos.quantity * worst_price)
        return worst_equity <= total_mm
