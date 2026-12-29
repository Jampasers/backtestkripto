"""Buy-and-Hold and configurable asset benchmark comparisons."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from backtestkripto.analytics.metrics import compute_drawdown_series
from backtestkripto.core.models import EquitySnapshot
from backtestkripto.utils.timeframes import periods_per_year


def compute_buy_and_hold_benchmark(
    *,
    df: pd.DataFrame,
    symbol: str,
    initial_capital: float,
    timeframe: str,
    fee_rate: float = 0.001,
    risk_free_rate: float = 0.0,
) -> dict[str, Any]:
    """Simulate a Buy-and-Hold benchmark over the exact same date range and initial capital."""
    if df.empty or len(df) < 2:
        return {
            "symbol": symbol,
            "total_return": 0.0,
            "cagr": 0.0,
            "max_drawdown": 0.0,
            "sharpe_ratio": 0.0,
            "final_equity": initial_capital,
            "equity_series": [],
        }

    closes = df["close"].astype(float).reset_index(drop=True)
    timestamps = pd.to_datetime(df["timestamp"], utc=True).reset_index(drop=True)
    entry_price = float(closes.iloc[0])
    qty = (initial_capital / (1.0 + fee_rate)) / entry_price
    eq_series = qty * closes

    final_equity = float(eq_series.iloc[-1])
    total_return = (final_equity - initial_capital) / initial_capital
    elapsed_years = max(
        0.0,
        (timestamps.iloc[-1] - timestamps.iloc[0]).total_seconds() / (365.0 * 86400.0),
    )
    cagr = (
        (final_equity / initial_capital) ** (1.0 / elapsed_years) - 1.0
        if elapsed_years > 1e-6 and final_equity > 0
        else 0.0
    )
    _, dd_pct = compute_drawdown_series(eq_series)
    max_dd = float(dd_pct.max())

    ppy = periods_per_year(timeframe)
    rets = eq_series.pct_change().dropna()
    rf_per_bar = (1.0 + risk_free_rate) ** (1.0 / ppy) - 1.0
    std = float(rets.std(ddof=1)) if len(rets) >= 2 else 0.0
    sharpe = float((rets - rf_per_bar).mean()) / std * math.sqrt(ppy) if std > 1e-12 else 0.0

    return {
        "symbol": symbol,
        "initial_capital": initial_capital,
        "final_equity": final_equity,
        "total_return": total_return,
        "cagr": cagr,
        "max_drawdown": max_dd,
        "sharpe_ratio": sharpe,
        "volatility": std * math.sqrt(ppy),
        "equity_curve": [
            {"timestamp": ts.isoformat(), "equity": float(eq)}
            for ts, eq in zip(timestamps, eq_series, strict=True)
        ],
    }


def compare_with_benchmark(
    strategy_equity: list[EquitySnapshot],
    benchmark: dict[str, Any],
    timeframe: str,
) -> dict[str, Any]:
    """Compute alpha, beta, information ratio, and excess return vs. benchmark."""
    if not strategy_equity or not benchmark.get("equity_curve"):
        return {}

    strat_s = pd.Series(
        [s.equity for s in strategy_equity],
        index=pd.to_datetime([s.timestamp for s in strategy_equity], utc=True),
    )
    bench_curve = benchmark["equity_curve"]
    bench_s = pd.Series(
        [b["equity"] for b in bench_curve],
        index=pd.to_datetime([b["timestamp"] for b in bench_curve], utc=True),
    )

    aligned = pd.concat([strat_s.rename("strat"), bench_s.rename("bench")], axis=1).dropna()
    if len(aligned) < 3:
        return {}

    r_s = aligned["strat"].pct_change().dropna()
    r_b = aligned["bench"].pct_change().dropna()
    cov = float(np.cov(r_s, r_b)[0, 1])
    var_b = float(np.var(r_b, ddof=1))
    beta = cov / var_b if var_b > 1e-15 else 0.0

    ppy = periods_per_year(timeframe)
    active = r_s - r_b
    tracking_err = float(active.std(ddof=1)) * math.sqrt(ppy)
    info_ratio = float(active.mean()) * ppy / tracking_err if tracking_err > 1e-12 else 0.0
    alpha_annual = (float(r_s.mean()) - beta * float(r_b.mean())) * ppy

    strat_ret = (float(aligned["strat"].iloc[-1]) / float(aligned["strat"].iloc[0])) - 1.0
    bench_ret = (float(aligned["bench"].iloc[-1]) / float(aligned["bench"].iloc[0])) - 1.0

    return {
        "benchmark_symbol": benchmark["symbol"],
        "strategy_total_return": strat_ret,
        "benchmark_total_return": bench_ret,
        "excess_return": strat_ret - bench_ret,
        "alpha_annualized": alpha_annual,
        "beta": beta,
        "information_ratio": info_ratio,
        "tracking_error": tracking_err,
    }
