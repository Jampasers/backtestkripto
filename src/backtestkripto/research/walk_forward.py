"""Rolling and anchored Walk-Forward Analysis with strict out-of-sample isolation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from backtestkripto.analytics.metrics import compute_performance_metrics
from backtestkripto.config.schema import AppConfig
from backtestkripto.core.models import EquitySnapshot, Trade
from backtestkripto.engine.backtester import BacktestEngine
from backtestkripto.research.optimizer import run_optimization


@dataclass(slots=True)
class WalkForwardWindowResult:
    """Single walk-forward fold results (IS selection -> unseen OOS evaluation)."""

    window_id: int
    in_sample_start: str
    in_sample_end: str
    out_of_sample_start: str
    out_of_sample_end: str
    selected_parameters: dict[str, Any]
    in_sample_score: float
    out_of_sample_score: float
    out_of_sample_metrics: dict[str, Any]


@dataclass
class WalkForwardResult:
    """Aggregate out-of-sample walk-forward validation report."""

    mode: str
    metric: str
    windows: list[WalkForwardWindowResult]
    aggregate_oos_metrics: dict[str, Any]
    aggregate_oos_trades: list[Trade]
    aggregate_oos_equity: list[EquitySnapshot]


def run_walk_forward(
    *,
    config: AppConfig,
    market_data: dict[str, pd.DataFrame],
    param_space: dict[str, list[Any]] | None = None,
) -> WalkForwardResult:
    """Execute rolling or anchored Walk-Forward Analysis.

    Strict invariant: parameter selection uses ONLY the in-sample slice; the out-of-sample
    slice is never seen during optimization.
    """
    wf_cfg = config.walk_forward
    mode = wf_cfg.mode.lower()
    metric = wf_cfg.metric
    is_bars = wf_cfg.in_sample_bars
    oos_bars = wf_cfg.out_of_sample_bars
    step_bars = wf_cfg.step_bars or oos_bars

    primary_sym = config.backtest.symbols[0]
    primary_df = market_data[primary_sym].sort_values("timestamp").reset_index(drop=True)
    total_bars = len(primary_df)

    windows: list[WalkForwardWindowResult] = []
    oos_trades: list[Trade] = []
    oos_equity: list[EquitySnapshot] = []
    running_capital = config.backtest.initial_capital

    window_idx = 0
    cursor = 0
    while cursor + is_bars + oos_bars <= total_bars:
        window_idx += 1
        is_start_idx = 0 if mode == "anchored" else cursor
        is_end_idx = cursor + is_bars
        oos_start_idx = is_end_idx
        oos_end_idx = min(total_bars, oos_start_idx + oos_bars)

        is_start_ts = primary_df["timestamp"].iloc[is_start_idx]
        is_end_ts = primary_df["timestamp"].iloc[is_end_idx - 1]
        oos_start_ts = primary_df["timestamp"].iloc[oos_start_idx]
        oos_end_ts = primary_df["timestamp"].iloc[oos_end_idx - 1]

        is_data = {
            sym: df[(df["timestamp"] >= is_start_ts) & (df["timestamp"] <= is_end_ts)].reset_index(
                drop=True
            )
            for sym, df in market_data.items()
        }
        oos_data = {
            sym: df[(df["timestamp"] >= oos_start_ts) & (df["timestamp"] <= oos_end_ts)].reset_index(
                drop=True
            )
            for sym, df in market_data.items()
        }

        # Optimize strictly on in-sample slice
        opt_res = run_optimization(
            config=config,
            market_data=is_data,
            param_space=param_space,
            metric=metric,
            max_workers=1,
        )
        best_params = (
            opt_res.best_trial.parameters
            if opt_res.best_trial is not None
            else dict(config.strategy.parameters)
        )
        is_score = opt_res.best_trial.score if opt_res.best_trial is not None else 0.0

        # Evaluate selected parameters strictly on unseen out-of-sample slice
        oos_cfg_dict = config.model_dump(mode="python")
        oos_cfg_dict["backtest"]["initial_capital"] = max(1.0, running_capital)
        oos_cfg_dict["strategy"]["parameters"] = best_params
        oos_cfg = AppConfig.model_validate(oos_cfg_dict)

        oos_res = BacktestEngine(oos_cfg).run(oos_data)
        oos_score = float(oos_res.metrics.get(metric, 0.0) or 0.0)
        running_capital = float(oos_res.metrics.get("final_equity", running_capital))

        oos_trades.extend(oos_res.trades)
        oos_equity.extend(oos_res.equity_curve)
        windows.append(
            WalkForwardWindowResult(
                window_id=window_idx,
                in_sample_start=str(is_start_ts),
                in_sample_end=str(is_end_ts),
                out_of_sample_start=str(oos_start_ts),
                out_of_sample_end=str(oos_end_ts),
                selected_parameters=best_params,
                in_sample_score=is_score,
                out_of_sample_score=oos_score,
                out_of_sample_metrics=oos_res.metrics,
            )
        )

        cursor += step_bars

    agg_metrics = compute_performance_metrics(
        equity_curve=oos_equity,
        trades=oos_trades,
        initial_capital=config.backtest.initial_capital,
        timeframe=config.backtest.timeframe,
        risk_free_rate=config.backtest.risk_free_rate,
    )
    return WalkForwardResult(
        mode=mode,
        metric=metric,
        windows=windows,
        aggregate_oos_metrics=agg_metrics,
        aggregate_oos_trades=oos_trades,
        aggregate_oos_equity=oos_equity,
    )
