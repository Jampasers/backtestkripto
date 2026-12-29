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
