"""Parameter optimization: Grid Search, Random Search, and Bayesian Optimization (GP-EI)."""

from __future__ import annotations

import ast
import itertools
import operator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import norm

from backtestkripto.config.schema import AppConfig
from backtestkripto.engine.backtester import BacktestEngine


@dataclass(slots=True)
class OptimizationTrial:
    """Single evaluated parameter combination."""

    trial_id: int
    parameters: dict[str, Any]
    score: float
    metrics: dict[str, Any]


@dataclass
class OptimizationResult:
    """Ranked output of a parameter optimization sweep."""

    method: str
    metric: str
    trials: list[OptimizationTrial]
    best_trial: OptimizationTrial | None


_SAFE_OPS: dict[type[ast.cmpop], Any] = {
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
}


def satisfies_constraints(params: dict[str, Any], constraints: list[str]) -> bool:
    """Safely evaluate simple parameter inequality constraints (e.g. 'fast_period < slow_period')."""
    for expr in constraints:
        tree = ast.parse(expr.strip(), mode="eval")
        node = tree.body
        if not isinstance(node, ast.Compare) or len(node.ops) != 1 or len(node.comparators) != 1:
            raise ValueError(f"Unsupported constraint expression: '{expr}'")

        def _resolve(n: ast.expr, expr_str: str = expr) -> Any:
            if isinstance(n, ast.Name):
                if n.id not in params:
                    raise ValueError(f"Unknown parameter '{n.id}' in constraint '{expr_str}'")
                return params[n.id]
            if isinstance(n, ast.Constant):
                return n.value
            raise ValueError(f"Unsupported AST node in constraint '{expr_str}'")

        op_fn = _SAFE_OPS.get(type(node.ops[0]))
        if op_fn is None:
            raise ValueError(f"Unsupported operator in constraint '{expr}'")
        if not bool(op_fn(_resolve(node.left), _resolve(node.comparators[0]))):
            return False
    return True


def _evaluate_candidate(args: tuple[int, dict[str, Any], dict[str, Any], dict[str, pd.DataFrame], str]) -> OptimizationTrial:
    trial_id, base_cfg_dict, params, market_data, metric = args
    cfg_dict = dict(base_cfg_dict)
    strat_dict = dict(cfg_dict["strategy"])
    merged_params = dict(strat_dict.get("parameters", {}))
    merged_params.update(params)
    strat_dict["parameters"] = merged_params
    cfg_dict["strategy"] = strat_dict

    cfg = AppConfig.model_validate(cfg_dict)
    result = BacktestEngine(cfg).run(market_data)
    raw_score = result.metrics.get(metric, 0.0)
    score = float(raw_score) if raw_score is not None and np.isfinite(float(raw_score)) else -1e9
    return OptimizationTrial(
        trial_id=trial_id,
        parameters=merged_params,
        score=score,
        metrics=result.metrics,
    )


def _generate_grid_candidates(
    param_space: dict[str, list[Any]],
    constraints: list[str],
) -> list[dict[str, Any]]:
    if not param_space:
        return [{}]
    keys = list(param_space.keys())
    values = [param_space[k] for k in keys]
    candidates: list[dict[str, Any]] = []
    for combo in itertools.product(*values):
        params = dict(zip(keys, combo, strict=True))
        if satisfies_constraints(params, constraints):
            candidates.append(params)
    return candidates


def _gp_expected_improvement(
    x_obs: np.ndarray,
    y_obs: np.ndarray,
    x_cand: np.ndarray,
    length_scale: float = 1.0,
    noise: float = 1e-4,
) -> np.ndarray:
    """Compute Gaussian Process Expected Improvement acquisition scores over discrete candidates."""
    k_xx = np.exp(-0.5 * cdist(x_obs, x_obs, "sqeuclidean") / (length_scale**2)) + noise * np.eye(
        len(x_obs)
    )
    k_xs = np.exp(-0.5 * cdist(x_obs, x_cand, "sqeuclidean") / (length_scale**2))
    inv_k = np.linalg.pinv(k_xx)
    mu = k_xs.T @ inv_k @ y_obs
    var = np.maximum(1e-9, 1.0 - np.sum((k_xs.T @ inv_k) * k_xs.T, axis=1))
    sigma = np.sqrt(var)

    best_y = float(np.max(y_obs))
    z = (mu - best_y) / sigma
    ei = (mu - best_y) * norm.cdf(z) + sigma * norm.pdf(z)
    return np.asarray(ei, dtype=float)


def run_optimization(
    *,
    config: AppConfig,
    market_data: dict[str, pd.DataFrame],
    param_space: dict[str, list[Any]] | None = None,
    method: str | None = None,
    metric: str | None = None,
    n_trials: int | None = None,
    constraints: list[str] | None = None,
    max_workers: int | None = None,
) -> OptimizationResult:
    """Run Grid Search, Random Search, or Bayesian Optimization over strategy parameters."""
    opt_cfg = config.optimization
    resolved_space = param_space if param_space is not None else opt_cfg.param_space
    resolved_method = (method or opt_cfg.method).lower()
    resolved_metric = metric or opt_cfg.metric
    resolved_n_trials = n_trials or opt_cfg.n_trials
    resolved_constraints = constraints if constraints is not None else opt_cfg.constraints
    resolved_workers = max_workers or opt_cfg.max_workers

    all_candidates = _generate_grid_candidates(resolved_space, resolved_constraints)
    if not all_candidates:
        return OptimizationResult(
            method=resolved_method, metric=resolved_metric, trials=[], best_trial=None
        )

    base_cfg_dict = config.model_dump(mode="python")
    rng = np.random.default_rng(config.backtest.seed)

    if resolved_method == "bayesian" and len(all_candidates) > 4:
        # Encode discrete candidates into normalized feature vectors for GP surrogate
        keys = sorted(resolved_space.keys())
        val_maps = {k: {v: i for i, v in enumerate(resolved_space[k])} for k in keys}
        feat_matrix = np.array(
            [
                [
                    val_maps[k][c[k]] / max(1, len(resolved_space[k]) - 1)
                    for k in keys
                ]
                for c in all_candidates
            ],
            dtype=float,
        )

        budget = min(resolved_n_trials, len(all_candidates))
        n_init = min(max(3, budget // 3), budget)
        chosen_indices = list(rng.choice(len(all_candidates), size=n_init, replace=False))
        trials: list[OptimizationTrial] = []

        for t_idx, cand_idx in enumerate(chosen_indices, start=1):
            trials.append(
                _evaluate_candidate(
                    (t_idx, base_cfg_dict, all_candidates[int(cand_idx)], market_data, resolved_metric)
                )
            )

        evaluated_set = set(int(i) for i in chosen_indices)
        while len(trials) < budget:
            remaining_indices = [i for i in range(len(all_candidates)) if i not in evaluated_set]
            if not remaining_indices:
                break
            x_obs = feat_matrix[list(evaluated_set)]
            y_obs = np.array([t.score for t in trials], dtype=float)
            x_rem = feat_matrix[remaining_indices]
            ei = _gp_expected_improvement(x_obs, y_obs, x_rem)
            next_idx = remaining_indices[int(np.argmax(ei))]
            evaluated_set.add(next_idx)
            trials.append(
                _evaluate_candidate(
                    (
                        len(trials) + 1,
                        base_cfg_dict,
                        all_candidates[next_idx],
                        market_data,
                        resolved_metric,
                    )
                )
            )

        ranked = sorted(trials, key=lambda t: t.score, reverse=True)
        return OptimizationResult(
            method=resolved_method,
            metric=resolved_metric,
            trials=ranked,
            best_trial=ranked[0] if ranked else None,
        )

    # Grid or Random Search
    if resolved_method == "random" and len(all_candidates) > resolved_n_trials:
        picked = rng.choice(len(all_candidates), size=resolved_n_trials, replace=False)
        selected = [all_candidates[int(i)] for i in picked]
    else:
        selected = all_candidates

    tasks = [
        (i + 1, base_cfg_dict, params, market_data, resolved_metric)
        for i, params in enumerate(selected)
    ]

    if resolved_workers > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=resolved_workers) as executor:
            trials = list(executor.map(_evaluate_candidate, tasks))
    else:
        trials = [_evaluate_candidate(task) for task in tasks]

    ranked = sorted(trials, key=lambda t: t.score, reverse=True)
    return OptimizationResult(
        method=resolved_method,
        metric=resolved_metric,
        trials=ranked,
        best_trial=ranked[0] if ranked else None,
    )
