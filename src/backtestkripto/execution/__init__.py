"""Execution simulation: fees, slippage, margin, and order fill mechanics."""

from backtestkripto.execution.fees import EXCHANGE_FEE_PRESETS, FeeModel
from backtestkripto.execution.margin import MarginModel
from backtestkripto.execution.simulator import ExecutionSimulator, StopTargetHit
from backtestkripto.execution.slippage import (
    FixedSlippage,
    MarketImpactSlippage,
    PercentageSlippage,
    SlippageModel,
    VolumeBasedSlippage,
    build_slippage_model,
)

__all__ = [
    "EXCHANGE_FEE_PRESETS",
    "ExecutionSimulator",
    "FeeModel",
    "FixedSlippage",
    "MarginModel",
    "MarketImpactSlippage",
    "PercentageSlippage",
    "SlippageModel",
    "StopTargetHit",
    "VolumeBasedSlippage",
    "build_slippage_model",
]
