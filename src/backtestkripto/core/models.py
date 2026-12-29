"""Core domain data structures for BacktestKripto."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from backtestkripto.core.enums import (
    MarginMode,
    OrderStatus,
    OrderType,
    PositionSide,
    Side,
    TimeInForce,
)


@dataclass(slots=True)
class Candle:
    """Single normalized OHLCV bar in UTC."""

    timestamp: datetime
    symbol: str
    timeframe: str
    open: float
    high: float
    low: float
    close: float
    volume: float
    funding_rate: float | None = None
    open_interest: float | None = None
    mark_price: float | None = None
    index_price: float | None = None


@dataclass(slots=True)
class Order:
    """Represents a trading order managed through its full lifecycle."""

    order_id: str
    symbol: str
    side: Side
    order_type: OrderType
    quantity: float
    created_at: datetime
    price: float | None = None
    stop_price: float | None = None
    time_in_force: TimeInForce = TimeInForce.GTC
    expires_at: datetime | None = None
    reduce_only: bool = False
    position_id: str | None = None
    stop_loss: float | None = None
    take_profit: float | None = None
    trailing_stop_pct: float | None = None
    trailing_stop_atr: float | None = None
    break_even_trigger_r: float | None = None
    break_even_offset_pct: float = 0.0
    leverage: float = 1.0
    margin_mode: MarginMode = MarginMode.CASH
    status: OrderStatus = OrderStatus.PENDING
    filled_quantity: float = 0.0
    avg_fill_price: float = 0.0
    total_commission: float = 0.0
    reject_reason: str | None = None
    tag: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def remaining_quantity(self) -> float:
        return max(0.0, self.quantity - self.filled_quantity)

    @property
    def is_active(self) -> bool:
        return self.status in (
            OrderStatus.PENDING,
            OrderStatus.OPEN,
            OrderStatus.PARTIALLY_FILLED,
        )


@dataclass(slots=True)
class Fill:
    """Immutable record of an order execution fill."""

    fill_id: str
    order_id: str
    symbol: str
    side: Side
    timestamp: datetime
    quantity: float
    price: float
    commission: float
    slippage_cost: float
    is_maker: bool
    position_id: str | None = None
    tag: str = ""

    @property
    def notional(self) -> float:
        return self.quantity * self.price


@dataclass(slots=True)
class Position:
    """Open or closed trading position with full margin, PnL, and stop state."""

    position_id: str
    symbol: str
    side: PositionSide
    quantity: float
    entry_price: float
    opened_at: datetime
    leverage: float = 1.0
    margin_mode: MarginMode = MarginMode.CASH
    initial_margin: float = 0.0
    maintenance_margin_rate: float = 0.005
    stop_loss: float | None = None
    take_profit: float | None = None
    initial_stop_loss: float | None = None
    trailing_stop_pct: float | None = None
    trailing_stop_distance: float | None = None
    break_even_trigger_r: float | None = None
    break_even_offset_pct: float = 0.0
    break_even_activated: bool = False
    highest_price: float = 0.0
    lowest_price: float = 0.0
    realized_pnl: float = 0.0
    total_commission: float = 0.0
    total_funding: float = 0.0
    closed_quantity: float = 0.0
    exit_price: float | None = None
    closed_at: datetime | None = None
    exit_reason: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.highest_price == 0.0:
            self.highest_price = self.entry_price
        if self.lowest_price == 0.0:
            self.lowest_price = self.entry_price
        if self.initial_stop_loss is None and self.stop_loss is not None:
            self.initial_stop_loss = self.stop_loss

    @property
    def is_open(self) -> bool:
        return self.quantity > 1e-12 and self.closed_at is None

    @property
    def notional(self) -> float:
        return self.quantity * self.entry_price

    def unrealized_pnl(self, mark_price: float) -> float:
        if not self.is_open:
            return 0.0
        if self.side == PositionSide.LONG:
            return (mark_price - self.entry_price) * self.quantity
        return (self.entry_price - mark_price) * self.quantity

    def liquidation_price(self) -> float | None:
        """Estimate isolated liquidation price for leveraged futures positions."""
        if self.leverage <= 1.0 or self.margin_mode == MarginMode.CASH:
            return None
        mmr = self.maintenance_margin_rate
        if self.side == PositionSide.LONG:
            return max(0.0, self.entry_price * (1.0 - (1.0 / self.leverage) + mmr))
        return self.entry_price * (1.0 + (1.0 / self.leverage) - mmr)


@dataclass(slots=True)
class Trade:
    """Closed trade record (full or partial exit) for analytics and auditing."""

    trade_id: str
    position_id: str
    symbol: str
    side: PositionSide
    entry_time: datetime
    exit_time: datetime
    entry_price: float
    exit_price: float
    quantity: float
    gross_pnl: float
    commission: float
    funding_pnl: float
    slippage_cost: float
    net_pnl: float
    return_pct: float
    r_multiple: float | None
    holding_seconds: float
    exit_reason: str
    is_partial: bool = False
    leverage: float = 1.0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class EquitySnapshot:
    """Point-in-time portfolio state snapshot."""

    timestamp: datetime
    cash: float
    equity: float
    unrealized_pnl: float
    realized_pnl: float
    margin_used: float
    gross_exposure: float
    net_exposure: float
    open_positions: int
    drawdown: float = 0.0
    drawdown_pct: float = 0.0


@dataclass(slots=True)
class ExecutionLogEntry:
    """Structured audit log entry for engine events."""

    timestamp: datetime
    event_type: str
    symbol: str
    message: str
    details: dict[str, Any] = field(default_factory=dict)
