from __future__ import annotations

import pytest

from backtestkripto.research import optimize, walk_forward


def test_optimizer_ranks_candidates(config, candles):
    results = optimize(config, {"BTC/USDT": candles}, {"fast": [5, 8], "slow": [18, 21]}, metric="sharpe_ratio")
    assert len(results) == 4
    assert results[0].score >= results[-1].score


def test_optimizer_caps_combinatorial_explosion(config, candles):
    with pytest.raises(ValueError, match="combinations"):
        optimize(config, {"BTC/USDT": candles}, {"a": list(range(101)), "b": list(range(101))})


def test_walk_forward_keeps_train_before_test(config, candles):
    folds = walk_forward(config, {"BTC/USDT": candles}, {"fast": [5, 8], "slow": [18, 21]}, train_bars=400, test_bars=100)
    assert folds
    for fold in folds:
        assert fold.train_end < fold.test_start
        assert fold.out_of_sample_metrics["periods"] > 0


def test_out_of_sample_optimization_isolated_from_test_data(config, candles):
    from backtestkripto.research import evaluate_out_of_sample

    train = candles.iloc[:550].reset_index(drop=True)
    test = candles.iloc[550:].reset_index(drop=True)
    search_space = {"fast": [5, 8], "slow": [18, 21]}

    first = evaluate_out_of_sample(
        config=config,
        train_data={"BTC/USDT": train},
        test_data={"BTC/USDT": test},
        parameter_space=search_space,
        workers=1,
    )

    changed_test = test.copy()
    for column in ("open", "high", "low", "close"):
        changed_test[column] = changed_test[column] * 1.25
    second = evaluate_out_of_sample(
        config=config,
        train_data={"BTC/USDT": train},
        test_data={"BTC/USDT": changed_test},
        parameter_space=search_space,
        workers=1,
    )

    assert first.best_trial.parameters == second.best_trial.parameters
    assert first.best_trial.score == pytest.approx(second.best_trial.score)
    assert first.train_end < first.test_start
    assert first.best_trial.parameters == first.optimized.config["strategy"]["parameters"]
    assert first.best_trial.parameters["atr_period"] == config.strategy.parameters["atr_period"]
    assert first.best_trial.parameters["stop_atr"] == config.strategy.parameters["stop_atr"]
    assert first.baseline.config["strategy"]["parameters"] == config.strategy.parameters
    assert first.baseline.config["backtest"]["start"] == test.timestamp.iloc[0].isoformat()
    assert first.baseline.config["backtest"]["end"] == (
        test.timestamp.iloc[-1] + pd.Timedelta(config.backtest.timeframe)
    ).isoformat()
    assert first.optimized.config["backtest"]["start"] == first.baseline.config["backtest"]["start"]
    assert first.baseline.metrics["dataset_rows"]["BTC/USDT"] == len(test)


def test_out_of_sample_rejects_overlapping_train_and_test(config, candles):
    from backtestkripto.research import evaluate_out_of_sample

    with pytest.raises(ValueError, match="strictly after"):
        evaluate_out_of_sample(
            config=config,
            train_data={"BTC/USDT": candles.iloc[:500]},
            test_data={"BTC/USDT": candles.iloc[499:600]},
            parameter_space={"fast": [5], "slow": [18]},
            workers=1,
        )


def test_out_of_sample_rejects_missing_training_symbol(config, candles):
    from backtestkripto.research import evaluate_out_of_sample

    with pytest.raises(ValueError, match="Missing training datasets"):
        evaluate_out_of_sample(
            config=config,
            train_data={"ETH/USDT": candles.iloc[:500]},
            test_data={"BTC/USDT": candles.iloc[500:]},
            parameter_space={"fast": [5], "slow": [18]},
            workers=1,
        )
