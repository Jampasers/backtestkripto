"""Modular strategy interface, anti-lookahead context, and strategy registry."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import pandas as pd

from backtestkripto.core.enums import StrategyMode
from backtestkripto.core.events import SignalEvent
from backtestkripto.core.exceptions import LookAheadBiasError, StrategyError
from backtestkripto.core.models import Candle, Position


@dataclass(frozen=True, slots=True)
class StrategyMetadata:
    """Exportable metadata describing a strategy and its parameters."""

    name: str
    version: str
    description: str
    mode: StrategyMode
    parameters: dict[str, Any] = field(default_factory=dict)
    indicators: list[str] = field(default_factory=list)


class StrategyContext:
    """Read-only, strictly causal market and portfolio view passed to strategies on each bar.

    Enforces zero look-ahead bias: strategies can only read candles and indicators up to
    the current bar timestamp `current_time` and completed higher-timeframe bars.
    """

    def __init__(
        self,
        *,
        current_time: datetime,
        bar_index: int,
        current_candles: dict[str, Candle],
        history_frames: dict[str, pd.DataFrame],
        indicator_frames: dict[str, pd.DataFrame],
        higher_tf_frames: dict[tuple[str, str], pd.DataFrame],
        open_positions: list[Position],
        equity: float,
        cash: float,
    ) -> None:
        self.current_time = current_time
        self.bar_index = bar_index
        self.current_candles = current_candles
        self._history_frames = history_frames
        self._indicator_frames = indicator_frames
        self._higher_tf_frames = higher_tf_frames
        self.open_positions = open_positions
        self.equity = equity
        self.cash = cash

    def history(self, symbol: str, lookback: int | None = None) -> pd.DataFrame:
        """Return historical OHLCV bars for `symbol` up to and including the current bar."""
        if symbol not in self._history_frames:
            raise StrategyError(f"Unknown symbol '{symbol}' in StrategyContext.")
        df = self._history_frames[symbol]
        if lookback is not None:
            if lookback <= 0:
                raise LookAheadBiasError("lookback must be positive; negative lookback is disallowed.")
            return df.iloc[-lookback:]
        return df

    def indicators(self, symbol: str) -> pd.DataFrame:
        """Return precomputed causal indicator values for `symbol` up to the current bar."""
        if symbol not in self._indicator_frames:
            return pd.DataFrame()
        return self._indicator_frames[symbol]

    def higher_timeframe(self, symbol: str, timeframe: str) -> pd.DataFrame:
        """Return completed higher-timeframe bars for `symbol` closed at or before `current_time`."""
        key = (symbol, timeframe)
        if key not in self._higher_tf_frames:
            return pd.DataFrame()
        return self._higher_tf_frames[key]

    def positions_for(self, symbol: str) -> list[Position]:
        return [p for p in self.open_positions if p.symbol == symbol]

    def has_position(self, symbol: str) -> bool:
        return any(p.symbol == symbol for p in self.open_positions)


class Strategy(ABC):
    """Base class for all BacktestKripto trading strategies."""

    name: str = "base_strategy"
    version: str = "1.0.0"
    description: str = "Base strategy interface"

    def __init__(
        self,
        parameters: dict[str, Any] | None = None,
        mode: StrategyMode = StrategyMode.LONG_ONLY,
    ) -> None:
        self.parameters: dict[str, Any] = dict(parameters or {})
        self.mode = mode
        self._initialized = False

    def initialize(self, symbols: list[str], timeframe: str) -> None:
        """Called once before the backtest loop starts."""
        self.symbols = list(symbols)
        self.timeframe = timeframe
        self._initialized = True

    def compute_indicators(self, symbol: str, df: pd.DataFrame) -> pd.DataFrame:
        """Compute strictly causal indicator columns from the full OHLCV series.

        Note: The engine slices the resulting DataFrame to `[:t+1]` before exposing it to
        `on_bar`, and verifies prefix invariance in look-ahead bias audits.
        """
        return pd.DataFrame(index=df.index)

    @abstractmethod
    def on_bar(self, context: StrategyContext) -> list[SignalEvent]:
        """Generate trading signals using only data available at `context.current_time`."""

    def manage_positions(self, context: StrategyContext) -> list[SignalEvent]:
        """Optional hook for custom exit or partial-close management of open positions."""
        return []

    def metadata(self) -> StrategyMetadata:
        return StrategyMetadata(
            name=self.name,
            version=self.version,
            description=self.description,
            mode=self.mode,
            parameters=dict(self.parameters),
        )


class StrategyRegistry:
    """Registry mapping strategy names to Strategy subclasses."""

    _registry: dict[str, type[Strategy]] = {}

    @classmethod
    def register(cls, strategy_cls: type[Strategy]) -> type[Strategy]:
        cls._registry[strategy_cls.name.lower()] = strategy_cls
        return strategy_cls

    @classmethod
    def create(
        cls,
        name: str,
        parameters: dict[str, Any] | None = None,
        mode: StrategyMode = StrategyMode.LONG_ONLY,
    ) -> Strategy:
        key = name.lower()
        if key not in cls._registry:
            available = ", ".join(sorted(cls._registry))
            raise StrategyError(f"Unknown strategy '{name}'. Available: {available}")
        return cls._registry[key](parameters=parameters, mode=mode)

    @classmethod
    def list_strategies(cls) -> list[str]:
        return sorted(cls._registry.keys())
