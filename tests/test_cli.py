"""End-to-end CLI command tests using Typer's CliRunner."""

from __future__ import annotations

import yaml
from typer.testing import CliRunner

from backtestkripto.cli.main import app
from backtestkripto.data.synthetic import generate_synthetic_ohlcv

runner = CliRunner()


def test_cli_full_workflow(tmp_path) -> None:
    csv_path = tmp_path / "btc_1h.csv"
    df = generate_synthetic_ohlcv(n_bars=250, timeframe="1h", seed=42)
    df.to_csv(csv_path, index=False)

    db_path = tmp_path / "cli_results.db"
    report_dir = tmp_path / "reports"
    cfg_path = tmp_path / "config.yaml"

    cfg_dict = {
        "backtest": {
            "name": "CLI E2E Test",
            "exchange": "binance",
            "market_type": "spot",
            "symbol": "BTC/USDT",
            "timeframe": "1h",
            "start_date": "2024-01-01",
            "end_date": "2024-02-01",
            "initial_capital": 10000,
            "quote_currency": "USDT",
            "db_path": str(db_path),
            "data_files": {"BTC/USDT": str(csv_path)},
        },
        "execution": {"fee_rate": 0.001, "slippage_bps": 5},
        "risk": {"max_risk_per_trade": 0.01, "max_drawdown": 0.25, "max_open_positions": 2},
        "strategy": {
            "name": "ema_crossover",
            "parameters": {"fast_period": 8, "slow_period": 21, "stop_loss_atr": 2.0},
        },
        "optimization": {
            "method": "grid",
            "metric": "total_return",
            "param_space": {"fast_period": [6, 10], "slow_period": [20, 30]},
            "constraints": ["fast_period < slow_period"],
        },
        "walk_forward": {
            "mode": "rolling",
            "in_sample_bars": 100,
            "out_of_sample_bars": 50,
            "metric": "total_return",
        },
    }
    cfg_path.write_text(yaml.safe_dump(cfg_dict), encoding="utf-8")

    # 1. version & strategies
    assert runner.invoke(app, ["version"]).exit_code == 0
    assert runner.invoke(app, ["strategies"]).exit_code == 0

    # 2. data validate
    val_res = runner.invoke(app, ["data", "validate", "--config", str(cfg_path)])
    assert val_res.exit_code == 0
    assert "PASS" in val_res.stdout

    # 3. run (twice so we can compare)
    r1 = runner.invoke(app, ["run", "--config", str(cfg_path), "--report-dir", str(report_dir)])
    assert r1.exit_code == 0
    r2 = runner.invoke(app, ["run", "--config", str(cfg_path)])
    assert r2.exit_code == 0

    # 4. runs & report & compare
    from backtestkripto.persistence import SQLiteStore

    runs = SQLiteStore(db_path).list_runs()
    assert len(runs) == 2
    run_id_1 = runs[0]["run_id"]
    run_id_2 = runs[1]["run_id"]

    assert runner.invoke(app, ["runs", "--db", str(db_path)]).exit_code == 0
    rep_res = runner.invoke(
        app,
        ["report", "--run-id", run_id_1, "--db", str(db_path), "--output-dir", str(report_dir)],
    )
    assert rep_res.exit_code == 0

    comp_html = tmp_path / "compare.html"
    comp_res = runner.invoke(
        app,
        [
            "compare",
            "--runs",
            run_id_1,
            "--runs",
            run_id_2,
            "--db",
            str(db_path),
            "--output-html",
            str(comp_html),
        ],
    )
    assert comp_res.exit_code == 0
    assert comp_html.exists()

    # 5. optimize & walk-forward
    assert runner.invoke(app, ["optimize", "--config", str(cfg_path)]).exit_code == 0
    assert runner.invoke(app, ["walk-forward", "--config", str(cfg_path)]).exit_code == 0
