"""Tests for optimization, walk-forward, Monte Carlo, robustness, SQLite store, and report exports."""

from __future__ import annotations

import pandas as pd

from backtestkripto.config.schema import AppConfig
from backtestkripto.engine.backtester import BacktestEngine
from backtestkripto.persistence import SQLiteStore
from backtestkripto.reporting import export_report_bundle, result_to_serializable_dict
from backtestkripto.research import (
    bootstrap_trade_returns,
    evaluate_overfitting_risk,
    fee_sensitivity_analysis,
    monte_carlo_trade_reshuffle,
    parameter_sensitivity_analysis,
    randomized_execution_stress_test,
    run_optimization,
    run_walk_forward,
    slippage_sensitivity_analysis,
)


def test_grid_random_and_bayesian_optimization(
    base_spot_config: AppConfig, btc_df: pd.DataFrame
) -> None:
    space = {"fast_period": [5, 10, 15], "slow_period": [15, 25, 40]}
    constraints = ["fast_period < slow_period"]

    grid = run_optimization(
        config=base_spot_config,
        market_data={"BTC/USDT": btc_df},
        param_space=space,
        method="grid",
        constraints=constraints,
    )
    # Valid pairs: (5,15),(5,25),(5,40),(10,15),(10,25),(10,40),(15,25),(15,40) = 8
    assert len(grid.trials) == 8
    assert grid.best_trial is not None
    assert grid.trials[0].score >= grid.trials[-1].score

    rand = run_optimization(
        config=base_spot_config,
        market_data={"BTC/USDT": btc_df},
        param_space=space,
        method="random",
        n_trials=4,
        constraints=constraints,
    )
    assert len(rand.trials) == 4

    bayes = run_optimization(
        config=base_spot_config,
        market_data={"BTC/USDT": btc_df},
        param_space=space,
        method="bayesian",
        n_trials=5,
        constraints=constraints,
    )
    assert len(bayes.trials) == 5
    assert bayes.best_trial is not None


def test_walk_forward_rolling_and_anchored(
    base_spot_config: AppConfig, btc_df: pd.DataFrame
) -> None:
    d = base_spot_config.model_dump(mode="python")
    d["walk_forward"] = {
        "mode": "rolling",
        "in_sample_bars": 120,
        "out_of_sample_bars": 60,
        "metric": "total_return",
    }
    d["optimization"] = {
        "method": "grid",
        "metric": "total_return",
        "param_space": {"fast_period": [6, 10], "slow_period": [20, 30]},
        "constraints": ["fast_period < slow_period"],
    }
    cfg = AppConfig.model_validate(d)
    wf = run_walk_forward(config=cfg, market_data={"BTC/USDT": btc_df})
    assert len(wf.windows) == 3
    for w in wf.windows:
        # Strict chronological isolation: IS end < OOS start
        assert w.in_sample_end < w.out_of_sample_start

    d["walk_forward"]["mode"] = "anchored"
    wf_anc = run_walk_forward(config=AppConfig.model_validate(d), market_data={"BTC/USDT": btc_df})
    assert len(wf_anc.windows) == 3
    assert wf_anc.windows[0].in_sample_start == wf_anc.windows[-1].in_sample_start


def test_robustness_suite_and_overfitting_validator(
    base_spot_config: AppConfig, btc_df: pd.DataFrame
) -> None:
    res = BacktestEngine(base_spot_config).run({"BTC/USDT": btc_df})
    mc = monte_carlo_trade_reshuffle(
        trades=res.trades,
        initial_capital=base_spot_config.backtest.initial_capital,
        n_simulations=100,
        seed=42,
    )
    assert mc["final_equity_p5"] <= mc["final_equity_p50"] <= mc["final_equity_p95"]

    bs = bootstrap_trade_returns(trades=res.trades, n_bootstrap=100, seed=42)
    assert bs["mean_pnl_ci_low"] <= bs["mean_pnl_ci_high"]

    slip_sens = slippage_sensitivity_analysis(
        config=base_spot_config,
        market_data={"BTC/USDT": btc_df},
        slippage_bps_levels=[0.0, 20.0],
    )
    assert len(slip_sens) == 2

    fee_sens = fee_sensitivity_analysis(
        config=base_spot_config,
        market_data={"BTC/USDT": btc_df},
        fee_rates=[0.0, 0.002],
    )
    assert len(fee_sens) == 2

    param_sens = parameter_sensitivity_analysis(
        config=base_spot_config,
        market_data={"BTC/USDT": btc_df},
        parameter_name="fast_period",
        values=[6, 12],
    )
    assert len(param_sens) == 2

    stress = randomized_execution_stress_test(
        config=base_spot_config,
        market_data={"BTC/USDT": btc_df},
        n_runs=4,
        seed=42,
    )
    assert stress["return_min"] <= stress["return_median"] <= stress["return_max"]

    ovf = evaluate_overfitting_risk(
        in_sample_sharpe=2.5,
        out_of_sample_sharpe=0.2,
        n_trials_tested=50,
        n_observations=365,
    )
    assert ovf["overfitting_risk"] == "high"


def test_sqlite_persistence_and_report_exports(
    tmp_path, base_spot_config: AppConfig, btc_df: pd.DataFrame
) -> None:
    res = BacktestEngine(base_spot_config).run({"BTC/USDT": btc_df})
    store = SQLiteStore(base_spot_config.backtest.db_path)
    run_id = store.save_run(res)

    loaded = store.get_run(run_id)
    assert loaded["run_id"] == run_id
    assert loaded["strategy_name"] == "ema_crossover"
    assert len(loaded["equity_curve"]) == len(res.equity_curve)
    assert len(store.list_runs()) == 1

    out_dir = tmp_path / "reports"
    written = export_report_bundle(
        result_to_serializable_dict(res),
        out_dir,
        market_data=res.market_data,
        indicator_data=res.indicator_data,
    )
    assert written["html"].exists()
    assert written["json"].exists()
    assert written["trades_csv"].exists()
    assert written["equity_csv"].exists()
    assert "Backtest Report" in written["html"].read_text(encoding="utf-8")
