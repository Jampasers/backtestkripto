"""Bounded parameter search and chronological walk-forward validation."""

from __future__ import annotations

import itertools
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from backtestkripto.config import AppConfig
from backtestkripto.engine import BacktestEngine


@dataclass(slots=True)
class OptimizationTrial:
    parameters: dict[str, Any]
    score: float
    metrics: dict[str, Any]


def _evaluate(payload: tuple[dict[str, Any], dict[str, pd.DataFrame], dict[str, Any], str]) -> OptimizationTrial:
    config_dict, market_data, parameters, metric = payload
    config_dict["strategy"]["parameters"] = parameters
    try:
        result = BacktestEngine(AppConfig.from_dict(config_dict)).run(market_data)
        value = result.metrics.get(metric)
        score = float(value) if value is not None and np.isfinite(value) else -1e12
        return OptimizationTrial(parameters, score, result.metrics)
    except Exception as exc:
        return OptimizationTrial(parameters, -1e12, {"error": str(exc)})


def optimize(
    config: AppConfig,
    market_data: dict[str, pd.DataFrame],
    parameter_space: dict[str, list[Any]],
    *,
    metric: str = "sharpe_ratio",
    method: str = "grid",
    n_trials: int = 100,
    workers: int = 1,
    seed: int | None = None,
    max_combinations: int = 10_000,
) -> list[OptimizationTrial]:
    if method not in {"grid", "random"}:
        raise ValueError("method must be grid or random")
    if n_trials < 1 or workers < 1 or max_combinations < 1:
        raise ValueError("n_trials, workers, and max_combinations must be positive")
    if not parameter_space or any(not values for values in parameter_space.values()):
        raise ValueError("parameter_space must contain non-empty value lists")
    keys = list(parameter_space)
    combinations = list(itertools.product(*(parameter_space[key] for key in keys)))
    if len(combinations) > max_combinations:
        raise ValueError(f"Search has {len(combinations):,} combinations; limit is {max_combinations:,}")
    if method == "random" and len(combinations) > n_trials:
        rng = np.random.default_rng(config.backtest.seed if seed is None else seed)
        selected = rng.choice(len(combinations), size=n_trials, replace=False)
        combinations = [combinations[int(index)] for index in selected]
    candidates = [dict(zip(keys, values, strict=True)) for values in combinations]
    tasks = [(config.to_dict(), market_data, candidate, metric) for candidate in candidates]
    if workers > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            trials = list(executor.map(_evaluate, tasks, chunksize=max(1, len(tasks) // (workers * 4))))
    else:
        trials = [_evaluate(task) for task in tasks]
    return sorted(trials, key=lambda trial: trial.score, reverse=True)


@dataclass(slots=True)
class WalkForwardFold:
    number: int
    train_start: str
    train_end: str
    test_start: str
    test_end: str
    selected_parameters: dict[str, Any]
    in_sample_score: float
    out_of_sample_metrics: dict[str, Any]


def walk_forward(
    config: AppConfig,
    market_data: dict[str, pd.DataFrame],
    parameter_space: dict[str, list[Any]],
    *,
    train_bars: int,
    test_bars: int,
    step_bars: int | None = None,
    workers: int = 1,
) -> list[WalkForwardFold]:
    """Optimize only on each training slice, then score on its later, unseen test slice."""
    if train_bars < 50 or test_bars < 1:
        raise ValueError("train_bars must be >= 50 and test_bars must be positive")
    step = test_bars if step_bars is None else step_bars
    if step < 1:
        raise ValueError("step_bars must be positive")
    primary = config.backtest.symbols[0]
    if primary not in market_data:
        raise ValueError(f"Primary symbol {primary} is missing")
    reference = market_data[primary].sort_values("timestamp").reset_index(drop=True)
    folds: list[WalkForwardFold] = []
    cursor, number = 0, 0
    while cursor + train_bars + test_bars <= len(reference):
        number += 1
        train = reference.iloc[cursor:cursor + train_bars]
        test = reference.iloc[cursor + train_bars:cursor + train_bars + test_bars]
        train_start, train_end = train.timestamp.iloc[0], train.timestamp.iloc[-1]
        test_start, test_end = test.timestamp.iloc[0], test.timestamp.iloc[-1]
        train_data = {
            symbol: frame[(frame.timestamp >= train_start) & (frame.timestamp <= train_end)].reset_index(drop=True)
            for symbol, frame in market_data.items()
        }
        test_data = {
            symbol: frame[(frame.timestamp >= test_start) & (frame.timestamp <= test_end)].reset_index(drop=True)
            for symbol, frame in market_data.items()
        }
        empty = [
            symbol for symbol in config.backtest.symbols
            if train_data.get(symbol, pd.DataFrame()).empty or test_data.get(symbol, pd.DataFrame()).empty
        ]
        if empty:
            raise ValueError(f"Walk-forward fold {number} has no aligned candles for: {', '.join(empty)}")
        ranked = optimize(config, train_data, parameter_space, workers=workers)
        best = ranked[0]
        test_dict = config.to_dict()
        test_dict["strategy"]["parameters"] = best.parameters
        out_of_sample = BacktestEngine(AppConfig.from_dict(test_dict)).run(test_data)
        folds.append(WalkForwardFold(
            number, str(train_start), str(train_end), str(test_start), str(test_end),
            best.parameters, best.score, out_of_sample.metrics,
        ))
        cursor += step
    if not folds:
        raise ValueError("Not enough data to produce one walk-forward fold")
    return folds
