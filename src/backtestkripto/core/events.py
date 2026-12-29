"""Event definitions for the event-driven backtesting engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from backtestkripto.core.enums import OrderType, SignalDirection
from backtestkripto.core.models import Candle, Fill, Order


@dataclass(slots=True)
class BaseEvent:
    timestamp: datetime


@dataclass(slots=True)
class MarketEvent(BaseEvent):
    candles: dict[str, Candle]


@dataclass(slots=True)
class SignalEvent(BaseEvent):
    symbol: str
    direction: SignalDirection
    strength: float = 1.0
    order_type: OrderType = OrderType.MARKET
    limit_price: float | None = None
    stop_price: float | None = None
    stop_loss: float | None = None
    take_profit: float | None = None
    trailing_stop_pct: float | None = None
    trailing_stop_atr: float | None = None
    break_even_trigger_r: float | None = None
    break_even_offset_pct: float = 0.0
    size_fraction: float | None = None  # For partial closes or custom scaling
    quantity_override: float | None = None
    expires_in_bars: int | None = None
    tag: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class OrderEvent(BaseEvent):
    order: Order


@dataclass(slots=True)
class FillEvent(BaseEvent):
    fill: Fill


@dataclass(slots=True)
class FundingEvent(BaseEvent):
    symbol: str
    funding_rate: float
    mark_price: float
    payment: float
    position_id: str


@dataclass(slots=True)
class LiquidationEvent(BaseEvent):
    symbol: str
    position_id: str
    liquidation_price: float
    quantity: float
    loss: float
