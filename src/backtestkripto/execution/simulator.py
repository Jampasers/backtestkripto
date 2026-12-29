"""Realistic candle-based order execution simulator."""

from __future__ import annotations

import itertools
from dataclasses import dataclass

from backtestkripto.config.schema import ExecutionSectionConfig
from backtestkripto.core.enums import (
    CollisionPolicy,
    OrderStatus,
    OrderType,
    PositionSide,
    Side,
    TimeInForce,
)
from backtestkripto.core.models import Candle, Fill, Order, Position
from backtestkripto.execution.fees import FeeModel
from backtestkripto.execution.slippage import SlippageModel, build_slippage_model


@dataclass(slots=True)
class StopTargetHit:
    """Result of intrabar stop-loss / take-profit collision evaluation."""

    reason: str  # "stop_loss" or "take_profit"
    trigger_price: float
    is_maker: bool


class ExecutionSimulator:
    """Simulates realistic order fills, partial fills, gap-through-stops, and SL/TP collisions."""

    def __init__(
        self,
        config: ExecutionSectionConfig,
        fee_model: FeeModel | None = None,
        slippage_model: SlippageModel | None = None,
    ) -> None:
        self.config = config
        self.fee_model = fee_model or FeeModel.from_config(config)
        self.slippage_model = slippage_model or build_slippage_model(config)
        self._fill_seq = itertools.count(1)

    def _next_fill_id(self) -> str:
        return f"FILL-{next(self._fill_seq):06d}"

    def try_execute_order(
        self,
        order: Order,
        candle: Candle,
        available_cash: float,
    ) -> Fill | None:
        """Attempt to execute an active order against the given OHLCV candle."""
        if not order.is_active:
            return None

        # Expiration check
        if order.expires_at is not None and candle.timestamp > order.expires_at:
            order.status = OrderStatus.EXPIRED
            return None

        if order.status == OrderStatus.PENDING:
            order.status = OrderStatus.OPEN

        trigger_price: float | None = None
        is_maker = False

        if order.order_type == OrderType.MARKET:
            # Market orders execute at bar open (or bar close if explicitly configured same-bar)
            trigger_price = candle.open
            is_maker = False

        elif order.order_type == OrderType.LIMIT:
            if order.price is None:
                order.status = OrderStatus.REJECTED
                order.reject_reason = "Limit order missing limit price."
                return None
            if order.side == Side.BUY and candle.low <= order.price:
                trigger_price = min(candle.open, order.price) if candle.open < order.price else order.price
                is_maker = candle.open >= order.price
            elif order.side == Side.SELL and candle.high >= order.price:
                trigger_price = max(candle.open, order.price) if candle.open > order.price else order.price
                is_maker = candle.open <= order.price

        elif order.order_type == OrderType.STOP_MARKET:
            if order.stop_price is None:
                order.status = OrderStatus.REJECTED
                order.reject_reason = "Stop-market order missing stop_price."
                return None
            if order.side == Side.BUY and candle.high >= order.stop_price:
                # Gap-through-stop: if open is already above stop_price, fills at open
                trigger_price = max(candle.open, order.stop_price)
                is_maker = False
            elif order.side == Side.SELL and candle.low <= order.stop_price:
                # Gap-through-stop: if open is already below stop_price, fills at open
                trigger_price = min(candle.open, order.stop_price)
                is_maker = False

        elif order.order_type == OrderType.STOP_LIMIT:
            if order.stop_price is None or order.price is None:
                order.status = OrderStatus.REJECTED
                order.reject_reason = "Stop-limit order missing stop_price or limit price."
                return None
            triggered = (
                (order.side == Side.BUY and candle.high >= order.stop_price)
                or (order.side == Side.SELL and candle.low <= order.stop_price)
            )
            if triggered:
                if order.side == Side.BUY and candle.low <= order.price:
                    trigger_price = min(order.price, max(candle.open, order.stop_price))
                    is_maker = True
                elif order.side == Side.SELL and candle.high >= order.price:
                    trigger_price = max(order.price, min(candle.open, order.stop_price))
                    is_maker = True

        if trigger_price is None:
            if order.time_in_force in (TimeInForce.IOC, TimeInForce.FOK):
                order.status = OrderStatus.CANCELED
            return None

        # Liquidity constraint & partial fill calculation
        max_fillable = candle.volume * self.config.max_volume_participation
        remaining = order.remaining_quantity
        if max_fillable <= 0.0:
            if order.time_in_force in (TimeInForce.IOC, TimeInForce.FOK):
                order.status = OrderStatus.CANCELED
            return None

        if remaining > max_fillable:
            if order.time_in_force == TimeInForce.FOK or not self.config.allow_partial_fills:
                order.status = OrderStatus.REJECTED
                order.reject_reason = (
                    f"Insufficient bar liquidity ({max_fillable:.6f} < {remaining:.6f})."
                )
                return None
            fill_qty = max_fillable
        else:
            fill_qty = remaining

        # Slippage application (limit fills never violate limit price)
        if is_maker and order.order_type in (OrderType.LIMIT, OrderType.STOP_LIMIT):
            exec_price = trigger_price
            slippage_cost = 0.0
        else:
            exec_price, slippage_cost = self.slippage_model.apply(
                trigger_price, order.side, fill_qty, candle.volume
            )
            if (
                order.order_type in (OrderType.LIMIT, OrderType.STOP_LIMIT)
                and order.price is not None
                and (
                    (order.side == Side.BUY and exec_price > order.price)
                    or (order.side == Side.SELL and exec_price < order.price)
                )
            ):
                exec_price = order.price
                slippage_cost = abs(exec_price - trigger_price) * fill_qty

        # Cash / margin sufficiency check for non-reduce-only orders
        notional = fill_qty * exec_price
        commission = self.fee_model.calculate(notional, is_maker=is_maker)
        if not order.reduce_only:
            required_cash = (notional / max(1.0, order.leverage)) + commission
            if required_cash > available_cash + 1e-9:
                order.status = OrderStatus.REJECTED
                order.reject_reason = (
                    f"Insufficient balance/margin: required {required_cash:.2f}, "
                    f"available {available_cash:.2f}."
                )
                return None

        # Update order state
        prev_filled = order.filled_quantity
        new_filled = prev_filled + fill_qty
        order.avg_fill_price = (
            (order.avg_fill_price * prev_filled + exec_price * fill_qty) / new_filled
        )
        order.filled_quantity = new_filled
        order.total_commission += commission

        if order.remaining_quantity <= 1e-12:
            order.status = OrderStatus.FILLED
        elif order.time_in_force == TimeInForce.IOC:
            order.status = OrderStatus.CANCELED
        else:
            order.status = OrderStatus.PARTIALLY_FILLED

        return Fill(
            fill_id=self._next_fill_id(),
            order_id=order.order_id,
            symbol=order.symbol,
            side=order.side,
            timestamp=candle.timestamp,
            quantity=fill_qty,
            price=exec_price,
            commission=commission,
            slippage_cost=slippage_cost,
            is_maker=is_maker,
            position_id=order.position_id,
            tag=order.tag,
        )

    def evaluate_position_stops(
        self,
        position: Position,
        candle: Candle,
    ) -> StopTargetHit | None:
        """Check whether a position's SL and/or TP triggered within the candle and resolve collisions."""
        if not position.is_open:
            return None

        sl = position.stop_loss
        tp = position.take_profit

        sl_hit = False
        tp_hit = False
        sl_price = sl or 0.0
        tp_price = tp or 0.0

        if position.side == PositionSide.LONG:
            if sl is not None and candle.low <= sl:
                sl_hit = True
                # Gap-through-stop: if bar opens below SL, execute at bar open
                sl_price = min(candle.open, sl)
            if tp is not None and candle.high >= tp:
                tp_hit = True
                tp_price = max(candle.open, tp)
        else:
            if sl is not None and candle.high >= sl:
                sl_hit = True
                sl_price = max(candle.open, sl)
            if tp is not None and candle.low <= tp:
                tp_hit = True
                tp_price = min(candle.open, tp)

        if not sl_hit and not tp_hit:
            return None
        if sl_hit and not tp_hit:
            return StopTargetHit(reason="stop_loss", trigger_price=sl_price, is_maker=False)
        if tp_hit and not sl_hit:
            return StopTargetHit(reason="take_profit", trigger_price=tp_price, is_maker=True)

        # Both hit in the same candle -> apply collision policy
        policy = self.config.collision_policy
        if policy == CollisionPolicy.OPTIMISTIC:
            return StopTargetHit(reason="take_profit", trigger_price=tp_price, is_maker=True)
        if policy == CollisionPolicy.OPEN_PROXIMITY:
            dist_sl = abs(candle.open - (sl or candle.open))
            dist_tp = abs(candle.open - (tp or candle.open))
            if dist_tp < dist_sl:
                return StopTargetHit(reason="take_profit", trigger_price=tp_price, is_maker=True)
        return StopTargetHit(reason="stop_loss", trigger_price=sl_price, is_maker=False)

    def create_stop_exit_fill(
        self,
        position: Position,
        hit: StopTargetHit,
        candle: Candle,
        order_id: str,
    ) -> Fill:
        """Create a realistic exit Fill for a triggered stop-loss or take-profit."""
        exit_side = Side.SELL if position.side == PositionSide.LONG else Side.BUY
        qty = position.quantity
        if hit.is_maker:
            exec_price = hit.trigger_price
            slippage_cost = 0.0
        else:
            exec_price, slippage_cost = self.slippage_model.apply(
                hit.trigger_price, exit_side, qty, candle.volume
            )
        commission = self.fee_model.calculate(qty * exec_price, is_maker=hit.is_maker)
        return Fill(
            fill_id=self._next_fill_id(),
            order_id=order_id,
            symbol=position.symbol,
            side=exit_side,
            timestamp=candle.timestamp,
            quantity=qty,
            price=exec_price,
            commission=commission,
            slippage_cost=slippage_cost,
            is_maker=hit.is_maker,
            position_id=position.position_id,
            tag=hit.reason,
        )
