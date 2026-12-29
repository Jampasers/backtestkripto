from __future__ import annotations

import pandas as pd
import pytest

from backtestkripto.metrics import compute_metrics


def test_metrics_known_equity_curve():
    timestamps = pd.date_range("2024-01-01", periods=4, freq="1D", tz="UTC")
    equity = pd.DataFrame({"timestamp": timestamps, "equity": [100, 110, 99, 121]})
    trades = pd.DataFrame({"net_pnl": [10, -11, 22]})
    metrics = compute_metrics(equity, trades, 100, "1d")
    assert metrics["final_equity"] == 121
    assert metrics["total_return_pct"] == pytest.approx(21)
    assert metrics["max_drawdown_pct"] == pytest.approx(-10)
    assert metrics["total_trades"] == 3
    assert metrics["profit_factor"] == pytest.approx(32 / 11)
