"""Advanced quantitative strategy research: optimization, walk-forward, robustness, validation."""

from backtestkripto.research.optimizer import (
    OptimizationResult,
    OptimizationTrial,
    run_optimization,
    satisfies_constraints,
)
from backtestkripto.research.robustness import (
    bootstrap_trade_returns,
    fee_sensitivity_analysis,
    monte_carlo_trade_reshuffle,
    parameter_sensitivity_analysis,
    randomized_execution_stress_test,
    slippage_sensitivity_analysis,
)
from backtestkripto.research.validation import detect_lookahead_bias, evaluate_overfitting_risk
from backtestkripto.research.walk_forward import (
    WalkForwardResult,
    WalkForwardWindowResult,
    run_walk_forward,
)

__all__ = [
    "OptimizationResult",
    "OptimizationTrial",
    "WalkForwardResult",
    "WalkForwardWindowResult",
    "bootstrap_trade_returns",
    "detect_lookahead_bias",
    "evaluate_overfitting_risk",
    "fee_sensitivity_analysis",
    "monte_carlo_trade_reshuffle",
    "parameter_sensitivity_analysis",
    "randomized_execution_stress_test",
    "run_optimization",
    "run_walk_forward",
    "satisfies_constraints",
    "slippage_sensitivity_analysis",
]
