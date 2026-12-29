"""Core domain enumerations for BacktestKripto."""

from enum import StrEnum


class MarketType(StrEnum):
    SPOT = "spot"
    FUTURES = "futures"
    PERPETUAL = "perpetual"


class Side(StrEnum):
    BUY = "buy"
    SELL = "sell"


class PositionSide(StrEnum):
    LONG = "long"
    SHORT = "short"


class OrderType(StrEnum):
    MARKET = "market"
    LIMIT = "limit"
    STOP_MARKET = "stop_market"
    STOP_LIMIT = "stop_limit"


class OrderStatus(StrEnum):
    PENDING = "pending"
    OPEN = "open"
    PARTIALLY_FILLED = "partially_filled"
    FILLED = "filled"
    CANCELED = "canceled"
    EXPIRED = "expired"
    REJECTED = "rejected"


class TimeInForce(StrEnum):
    GTC = "gtc"
    IOC = "ioc"
    FOK = "fok"
    GTD = "gtd"


class MarginMode(StrEnum):
    CASH = "cash"
    ISOLATED = "isolated"
    CROSS = "cross"


class CollisionPolicy(StrEnum):
    """Policy when both stop-loss and take-profit trigger within the same OHLCV candle."""

    CONSERVATIVE = "conservative"  # Assume stop-loss hits first (worst-case)
    OPTIMISTIC = "optimistic"  # Assume take-profit hits first (best-case)
    OPEN_PROXIMITY = "open_proximity"  # Whichever is closer to candle open


class SignalDirection(StrEnum):
    LONG = "long"
    SHORT = "short"
    EXIT_LONG = "exit_long"
    EXIT_SHORT = "exit_short"
    FLAT = "flat"


class StrategyMode(StrEnum):
    LONG_ONLY = "long_only"
    SHORT_ONLY = "short_only"
    LONG_SHORT = "long_short"
