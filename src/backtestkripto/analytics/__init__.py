"""Performance analytics and benchmarking."""

from backtestkripto.analytics.benchmark import (
    compare_with_benchmark,
    compute_buy_and_hold_benchmark,
)
from backtestkripto.analytics.metrics import (
    compute_drawdown_series,
    compute_max_drawdown_duration_hours,
    compute_performance_metrics,
    compute_period_returns,
)

__all__ = [
    "compare_with_benchmark",
    "compute_buy_and_hold_benchmark",
    "compute_drawdown_series",
    "compute_max_drawdown_duration_hours",
    "compute_performance_metrics",
    "compute_period_returns",
]
