"""Strategy framework and built-in quantitative strategies."""

from backtestkripto.strategies.base import (
    Strategy,
    StrategyContext,
    StrategyMetadata,
    StrategyRegistry,
)
from backtestkripto.strategies.builtin import (
    BUILTIN_STRATEGY_NAMES,
    ATRTrendFollowingStrategy,
    BollingerBandsStrategy,
    DonchianBreakoutStrategy,
    EMACrossoverStrategy,
    MACDStrategy,
    RSIMeanReversionStrategy,
    SMACrossoverStrategy,
    VWAPStrategy,
)

__all__ = [
    "ATRTrendFollowingStrategy",
    "BUILTIN_STRATEGY_NAMES",
    "BollingerBandsStrategy",
    "DonchianBreakoutStrategy",
    "EMACrossoverStrategy",
    "MACDStrategy",
    "RSIMeanReversionStrategy",
    "SMACrossoverStrategy",
    "Strategy",
    "StrategyContext",
    "StrategyMetadata",
    "StrategyRegistry",
    "VWAPStrategy",
]
