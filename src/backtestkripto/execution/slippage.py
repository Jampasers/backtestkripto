"""Configurable slippage and market impact models."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod

from backtestkripto.config.schema import ExecutionSectionConfig
from backtestkripto.core.enums import Side


class SlippageModel(ABC):
    """Computes execution price after adverse slippage and total quote slippage cost."""

    @abstractmethod
    def apply(
        self,
        reference_price: float,
        side: Side,
        quantity: float,
        candle_volume: float,
    ) -> tuple[float, float]:
        """Return (executed_price, total_slippage_cost_in_quote)."""


class FixedSlippage(SlippageModel):
    """Constant quote-currency price shift per unit."""

    def __init__(self, amount: float = 0.0) -> None:
        self.amount = max(0.0, amount)

    def apply(
        self,
        reference_price: float,
        side: Side,
        quantity: float,
        candle_volume: float,
    ) -> tuple[float, float]:
        if side == Side.BUY:
            exec_price = reference_price + self.amount
        else:
            exec_price = max(1e-12, reference_price - self.amount)
        cost = abs(exec_price - reference_price) * quantity
        return exec_price, cost


class PercentageSlippage(SlippageModel):
    """Basis-points percentage slippage relative to reference price."""

    def __init__(self, slippage_bps: float = 5.0) -> None:
        self.rate = max(0.0, slippage_bps) / 10_000.0

    def apply(
        self,
        reference_price: float,
        side: Side,
        quantity: float,
        candle_volume: float,
    ) -> tuple[float, float]:
        if side == Side.BUY:
            exec_price = reference_price * (1.0 + self.rate)
        else:
            exec_price = max(1e-12, reference_price * (1.0 - self.rate))
        cost = abs(exec_price - reference_price) * quantity
        return exec_price, cost


class VolumeBasedSlippage(SlippageModel):
    """Linear volume participation slippage: base_bps + impact_coeff * (qty / volume)."""

    def __init__(self, base_bps: float = 2.0, impact_coeff: float = 0.1) -> None:
        self.base_rate = max(0.0, base_bps) / 10_000.0
        self.impact_coeff = max(0.0, impact_coeff)

    def apply(
        self,
        reference_price: float,
        side: Side,
        quantity: float,
        candle_volume: float,
    ) -> tuple[float, float]:
        participation = quantity / max(candle_volume, 1e-12)
        total_rate = min(0.25, self.base_rate + self.impact_coeff * participation)
        if side == Side.BUY:
            exec_price = reference_price * (1.0 + total_rate)
        else:
            exec_price = max(1e-12, reference_price * (1.0 - total_rate))
        cost = abs(exec_price - reference_price) * quantity
        return exec_price, cost


class MarketImpactSlippage(SlippageModel):
    """Square-root market impact model: base_bps + impact_coeff * sqrt(qty / volume)."""

    def __init__(self, base_bps: float = 2.0, impact_coeff: float = 0.05) -> None:
        self.base_rate = max(0.0, base_bps) / 10_000.0
        self.impact_coeff = max(0.0, impact_coeff)

    def apply(
        self,
        reference_price: float,
        side: Side,
        quantity: float,
        candle_volume: float,
    ) -> tuple[float, float]:
        participation = max(0.0, quantity / max(candle_volume, 1e-12))
        total_rate = min(0.25, self.base_rate + self.impact_coeff * math.sqrt(participation))
        if side == Side.BUY:
            exec_price = reference_price * (1.0 + total_rate)
        else:
            exec_price = max(1e-12, reference_price * (1.0 - total_rate))
        cost = abs(exec_price - reference_price) * quantity
        return exec_price, cost


def build_slippage_model(config: ExecutionSectionConfig) -> SlippageModel:
    """Instantiate configured slippage model."""
    if config.slippage_model == "fixed":
        return FixedSlippage(config.fixed_slippage)
    if config.slippage_model == "volume":
        return VolumeBasedSlippage(
            base_bps=config.slippage_bps,
            impact_coeff=config.volume_impact_coeff,
        )
    if config.slippage_model == "market_impact":
        return MarketImpactSlippage(
            base_bps=config.slippage_bps,
            impact_coeff=config.volume_impact_coeff,
        )
    return PercentageSlippage(config.slippage_bps)
