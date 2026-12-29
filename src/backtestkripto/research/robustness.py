"""Robustness testing: Monte Carlo, bootstrap, slippage/fee/parameter sensitivity, randomized execution."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from backtestkripto.config.schema import AppConfig
from backtestkripto.core.models import Trade
from backtestkripto.engine.backtester import BacktestEngine


def monte_carlo_trade_reshuffle(
    *,
    trades: list[Trade],
    initial_capital: float,
    n_simulations: int = 500,
    seed: int = 42,
) -> dict[str, Any]:
    """Monte Carlo trade-sequence randomization to estimate drawdown & equity distributions."""
    if not trades:
        return {
            "n_simulations": n_simulations,
            "final_equity_p5": initial_capital,
            "final_equity_p50": initial_capital,
            "final_equity_p95": initial_capital,
            "max_drawdown_p50": 0.0,
            "max_drawdown_p95": 0.0,
            "probability_of_loss": 0.0,
        }

    rng = np.random.default_rng(seed)
    pnls = np.array([t.net_pnl for t in trades], dtype=float)
    final_equities = np.empty(n_simulations, dtype=float)
    max_dds = np.empty(n_simulations, dtype=float)

    for i in range(n_simulations):
        shuffled = rng.permutation(pnls)
        curve = initial_capital + np.cumsum(shuffled)
        curve = np.concatenate([[initial_capital], curve])
        peaks = np.maximum.accumulate(curve)
        dds = (peaks - curve) / np.where(peaks > 0, peaks, 1.0)
        final_equities[i] = float(curve[-1])
        max_dds[i] = float(np.max(dds))

    return {
        "n_simulations": n_simulations,
        "final_equity_p5": float(np.percentile(final_equities, 5)),
        "final_equity_p50": float(np.percentile(final_equities, 50)),
        "final_equity_p95": float(np.percentile(final_equities, 95)),
        "max_drawdown_p50": float(np.percentile(max_dds, 50)),
        "max_drawdown_p95": float(np.percentile(max_dds, 95)),
        "probability_of_loss": float(np.mean(final_equities < initial_capital)),
    }


def bootstrap_trade_returns(
    *,
    trades: list[Trade],
    n_bootstrap: int = 500,
    seed: int = 42,
) -> dict[str, Any]:
    """Non-parametric bootstrap (sampling with replacement) for mean trade PnL confidence interval."""
    if not trades:
        return {"mean_pnl_ci_low": 0.0, "mean_pnl_ci_high": 0.0, "prob_positive_expectancy": 0.0}

    rng = np.random.default_rng(seed)
    pnls = np.array([t.net_pnl for t in trades], dtype=float)
    n = len(pnls)
    means = np.empty(n_bootstrap, dtype=float)
    for i in range(n_bootstrap):
        sample = rng.choice(pnls, size=n, replace=True)
        means[i] = float(np.mean(sample))

    return {
        "n_bootstrap": n_bootstrap,
        "mean_pnl_ci_low": float(np.percentile(means, 2.5)),
        "mean_pnl_ci_high": float(np.percentile(means, 97.5)),
        "prob_positive_expectancy": float(np.mean(means > 0.0)),
    }


def slippage_sensitivity_analysis(
    *,
    config: AppConfig,
    market_data: dict[str, pd.DataFrame],
    slippage_bps_levels: list[float] | None = None,
) -> list[dict[str, Any]]:
    """Measure strategy degradation across increasing slippage levels."""
    levels = slippage_bps_levels or [0.0, 2.0, 5.0, 10.0, 25.0, 50.0]
    rows: list[dict[str, Any]] = []
    for bps in levels:
        d = config.model_dump(mode="python")
        d["execution"]["slippage_bps"] = float(bps)
        res = BacktestEngine(AppConfig.model_validate(d)).run(market_data)
        rows.append(
            {
                "slippage_bps": bps,
                "total_return": res.metrics["total_return"],
                "sharpe_ratio": res.metrics["sharpe_ratio"],
                "max_drawdown": res.metrics["max_drawdown"],
                "total_trades": res.metrics["total_trades"],
            }
        )
    return rows


def fee_sensitivity_analysis(
    *,
    config: AppConfig,
    market_data: dict[str, pd.DataFrame],
    fee_rates: list[float] | None = None,
) -> list[dict[str, Any]]:
    """Measure strategy degradation across varying exchange fee tiers."""
    rates = fee_rates or [0.0, 0.0004, 0.001, 0.002, 0.004]
    rows: list[dict[str, Any]] = []
    for rate in rates:
        d = config.model_dump(mode="python")
        d["execution"]["fee_rate"] = float(rate)
        d["execution"]["maker_fee"] = float(rate)
        d["execution"]["taker_fee"] = float(rate)
        res = BacktestEngine(AppConfig.model_validate(d)).run(market_data)
        rows.append(
            {
                "fee_rate": rate,
                "total_return": res.metrics["total_return"],
                "sharpe_ratio": res.metrics["sharpe_ratio"],
                "max_drawdown": res.metrics["max_drawdown"],
                "total_trades": res.metrics["total_trades"],
            }
        )
    return rows


def parameter_sensitivity_analysis(
    *,
    config: AppConfig,
    market_data: dict[str, pd.DataFrame],
    parameter_name: str,
    values: list[Any],
) -> list[dict[str, Any]]:
    """Sweep a single strategy parameter to test for sharp cliff overfitting vs. smooth plateaus."""
    rows: list[dict[str, Any]] = []
    for val in values:
        d = config.model_dump(mode="python")
        d["strategy"]["parameters"][parameter_name] = val
        res = BacktestEngine(AppConfig.model_validate(d)).run(market_data)
        rows.append(
            {
                "parameter": parameter_name,
                "value": val,
                "total_return": res.metrics["total_return"],
                "sharpe_ratio": res.metrics["sharpe_ratio"],
                "max_drawdown": res.metrics["max_drawdown"],
                "total_trades": res.metrics["total_trades"],
            }
        )
    return rows


def randomized_execution_stress_test(
    *,
    config: AppConfig,
    market_data: dict[str, pd.DataFrame],
    n_runs: int = 10,
    seed: int = 42,
) -> dict[str, Any]:
    """Perturb slippage & liquidity assumptions randomly across runs to evaluate execution fragility."""
    rng = np.random.default_rng(seed)
    returns: list[float] = []
    sharpes: list[float] = []
    base_bps = config.execution.slippage_bps
    for _ in range(n_runs):
        d = config.model_dump(mode="python")
        d["execution"]["slippage_bps"] = float(max(0.0, base_bps * rng.uniform(0.5, 2.5)))
        d["execution"]["max_volume_participation"] = float(rng.uniform(0.02, 0.25))
        res = BacktestEngine(AppConfig.model_validate(d)).run(market_data)
        returns.append(float(res.metrics["total_return"]))
        sharpes.append(float(res.metrics["sharpe_ratio"]))
    return {
        "n_runs": n_runs,
        "return_min": float(np.min(returns)),
        "return_median": float(np.median(returns)),
        "return_max": float(np.max(returns)),
        "sharpe_median": float(np.median(sharpes)),
    }
