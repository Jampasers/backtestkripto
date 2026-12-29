"""Statistical validation: look-ahead bias detection, overfitting & multiple-testing diagnostics."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm

from backtestkripto.config.schema import AppConfig
from backtestkripto.engine.backtester import BacktestEngine


def detect_lookahead_bias(
    *,
    config: AppConfig,
    market_data: dict[str, pd.DataFrame],
    cutoff_fraction: float = 0.6,
) -> dict[str, Any]:
    """Prefix-invariance look-ahead bias test.

    Runs the strategy on:
      (1) the full dataset (0..N), and
      (2) a mutated dataset where bars strictly after `cutoff` are drastically altered.
    If any indicator value, fill timestamp, or fill price on bars `0..cutoff` changes,
    look-ahead bias is detected.
    """
    primary_sym = config.backtest.symbols[0]
    n_bars = len(market_data[primary_sym])
    cutoff_idx = max(5, int(n_bars * cutoff_fraction))
    cutoff_ts = market_data[primary_sym]["timestamp"].iloc[cutoff_idx]

    base_result = BacktestEngine(config).run(market_data)

    # Perturb future bars strictly after cutoff_ts
    perturbed: dict[str, pd.DataFrame] = {}
    for sym, df in market_data.items():
        mod = df.copy()
        future_mask = mod["timestamp"] > cutoff_ts
        mod.loc[future_mask, ["open", "high", "low", "close"]] *= 1.75
        mod.loc[future_mask, "volume"] *= 3.0
        perturbed[sym] = mod

    perturbed_result = BacktestEngine(config).run(perturbed)

    base_fills = [
        (f.timestamp, f.symbol, f.side.value, round(f.price, 6), round(f.quantity, 6))
        for f in base_result.fills
        if pd.Timestamp(f.timestamp) <= pd.Timestamp(cutoff_ts)
    ]
    pert_fills = [
        (f.timestamp, f.symbol, f.side.value, round(f.price, 6), round(f.quantity, 6))
        for f in perturbed_result.fills
        if pd.Timestamp(f.timestamp) <= pd.Timestamp(cutoff_ts)
    ]

    fills_identical = base_fills == pert_fills

    # Also check indicator prefix invariance
    indicators_identical = True
    for sym in market_data:
        b_ind = base_result.indicator_data[sym].iloc[: cutoff_idx + 1]
        p_ind = perturbed_result.indicator_data[sym].iloc[: cutoff_idx + 1]
        if not b_ind.equals(p_ind):
            # Allow tiny floating tolerance
            try:
                np.testing.assert_allclose(
                    b_ind.to_numpy(dtype=float),
                    p_ind.to_numpy(dtype=float),
                    rtol=1e-9,
                    atol=1e-9,
                    equal_nan=True,
                )
            except AssertionError:
                indicators_identical = False

    return {
        "lookahead_detected": not (fills_identical and indicators_identical),
        "fills_prefix_invariant": fills_identical,
        "indicators_prefix_invariant": indicators_identical,
        "cutoff_timestamp": str(cutoff_ts),
        "checked_fills": len(base_fills),
    }


def evaluate_overfitting_risk(
    *,
    in_sample_sharpe: float,
    out_of_sample_sharpe: float,
    n_trials_tested: int,
    n_observations: int,
) -> dict[str, Any]:
    """Assess overfitting via IS/OOS degradation and Bailey-Lopez de Prado multiple-testing haircut."""
    degradation = (
        (in_sample_sharpe - out_of_sample_sharpe) / abs(in_sample_sharpe)
        if abs(in_sample_sharpe) > 1e-9
        else 0.0
    )

    # Expected maximum Sharpe under null hypothesis for M independent trials (Euler-Mascheroni approx)
    m = max(1, n_trials_tested)
    n_obs = max(2, n_observations)
    gamma = 0.5772156649
    if m == 1:
        expected_max_sr = 0.0
    else:
        expected_max_sr = (
            (1.0 - gamma) * norm.ppf(1.0 - 1.0 / m) + gamma * norm.ppf(1.0 - 1.0 / (m * math.e))
        ) / math.sqrt(max(1.0, n_obs / 365.0))

    deflated_sharpe_prob = float(
        norm.cdf((out_of_sample_sharpe - expected_max_sr) * math.sqrt(max(1.0, n_obs / 365.0)))
    )

    risk_flag = "low"
    if degradation > 0.50 or out_of_sample_sharpe <= 0.0:
        risk_flag = "high"
    elif degradation > 0.25 or deflated_sharpe_prob < 0.70:
        risk_flag = "moderate"

    return {
        "in_sample_sharpe": in_sample_sharpe,
        "out_of_sample_sharpe": out_of_sample_sharpe,
        "is_to_oos_degradation": degradation,
        "n_trials_tested": m,
        "multiple_testing_threshold_sharpe": float(expected_max_sr),
        "deflated_sharpe_probability": deflated_sharpe_prob,
        "overfitting_risk": risk_flag,
        "survivorship_bias_note": (
            "Testing only currently active high-cap pairs (e.g., BTC/USDT, ETH/USDT) introduces "
            "survivorship bias if applied to altcoin universe selection; include delisted pairs "
            "when researching cross-sectional altcoin strategies."
        ),
    }
