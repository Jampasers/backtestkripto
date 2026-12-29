"""Command-line interface for data preparation, simulation, and research."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import typer
from rich.console import Console
from rich.table import Table

from backtestkripto.config import load_config
from backtestkripto.data import (
    DataDownloadError,
    download_ohlcv,
    load_ohlcv,
    save_ohlcv,
    synthetic_ohlcv,
    validate_dataset,
)
from backtestkripto.engine import BacktestEngine
from backtestkripto.reporting import export_result
from backtestkripto.research import evaluate_out_of_sample, optimize, walk_forward
from backtestkripto.strategies import available_strategies

app = typer.Typer(no_args_is_help=True, help="Research-grade cryptocurrency backtesting CLI.")
data_app = typer.Typer(help="Historical data download and validation.")
app.add_typer(data_app, name="data")
console = Console()


def _load_config_data(config_path: Path, data_path: Path | None, data_dir: Path | None = None):
    config = load_config(config_path)
    if data_path and data_dir:
        raise typer.BadParameter("Use either --data or --data-dir, not both")
    files: dict[str, pd.DataFrame] = {}
    if data_path:
        if len(config.backtest.symbols) != 1:
            raise typer.BadParameter("--data is for one symbol; use --data-dir for multiple symbols")
        files[config.backtest.symbols[0]] = load_ohlcv(data_path)
    else:
        folder = data_dir or Path("data")
        for symbol in config.backtest.symbols:
            safe = symbol.replace("/", "").replace(":", "")
            candidates = [folder / f"{safe}_{config.backtest.timeframe}.parquet", folder / f"{safe}_{config.backtest.timeframe}.csv"]
            found = next((path for path in candidates if path.exists()), None)
            if found is None:
                raise FileNotFoundError(f"No dataset for {symbol} in {folder}")
            files[symbol] = load_ohlcv(found)
    for symbol, frame in list(files.items()):
        if config.backtest.start:
            start = pd.Timestamp(config.backtest.start)
            start = start.tz_localize("UTC") if start.tzinfo is None else start.tz_convert("UTC")
            frame = frame[frame.timestamp >= start]
        if config.backtest.end:
            end = pd.Timestamp(config.backtest.end)
            end = end.tz_localize("UTC") if end.tzinfo is None else end.tz_convert("UTC")
            frame = frame[frame.timestamp < end]
        if frame.empty:
            raise ValueError(f"No candles left in configured date range for {symbol}")
        files[symbol] = frame.reset_index(drop=True)
    return config, files


def _parse_parameters(entries: list[str]) -> dict[str, list[object]]:
    result: dict[str, list[object]] = {}
    for entry in entries:
        if "=" not in entry:
            raise typer.BadParameter(f"Invalid --param {entry!r}; expected key=v1,v2")
        key, raw_values = entry.split("=", 1)
        values: list[object] = []
        for raw in raw_values.split(","):
            try:
                values.append(int(raw))
            except ValueError:
                try:
                    values.append(float(raw))
                except ValueError:
                    values.append(raw)
        if not key or not values:
            raise typer.BadParameter(f"Invalid parameter dimension: {entry}")
        result[key] = values
    return result


@app.command()
def strategies() -> None:
    """List built-in strategy implementations."""
    for name in available_strategies():
        console.print(f"• {name}")


@app.command()
def run(
    config: Path = typer.Option(..., "--config", "-c", exists=True, dir_okay=False),
    data: Path | None = typer.Option(None, "--data", exists=True, dir_okay=False),
    data_dir: Path | None = typer.Option(None, "--data-dir", exists=True, file_okay=False),
    output: Path = typer.Option(Path("reports"), "--output", "-o"),
) -> None:
    """Run a historical simulation and export all result artifacts."""
    cfg, market_data = _load_config_data(config, data, data_dir)
    result = BacktestEngine(cfg).run(market_data)
    paths = export_result(result, output)
    _print_metrics(result.metrics)
    console.print("\n[green]Reports written:[/green]")
    for path in paths:
        console.print(f"  {path}")


@data_app.command("download")
def data_download(
    exchange: str = typer.Option("binance", "--exchange", help="CCXT exchange id, e.g. binance, okx, bybit, kraken."),
    symbol: str = typer.Option("BTC/USDT", "--symbol"),
    timeframe: str = typer.Option("1h", "--timeframe"),
    start: str = typer.Option(..., "--start"),
    end: str = typer.Option(..., "--end"),
    market_type: str = typer.Option("spot", "--market-type"),
    output: Path = typer.Option(Path("data/BTCUSDT_1h.parquet"), "--output", "-o"),
) -> None:
    """Download paginated public exchange candles with CCXT."""
    try:
        frame = download_ohlcv(exchange, symbol, timeframe, start, end, market_type=market_type)
    except DataDownloadError as exc:
        console.print(f"[red]Download failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc
    save_ohlcv(frame, output)
    console.print(f"[green]Saved {len(frame):,} candles to {output}[/green]")
    console.print_json(json.dumps(validate_dataset(frame, timeframe), indent=2))


@data_app.command("validate")
def data_validate(
    data: Path = typer.Argument(..., exists=True, dir_okay=False),
    timeframe: str = typer.Option("1h", "--timeframe"),
) -> None:
    """Validate OHLCV structure and report missing candle intervals."""
    console.print_json(json.dumps(validate_dataset(load_ohlcv(data), timeframe), indent=2))


@data_app.command("synthetic")
def data_synthetic(
    output: Path = typer.Option(Path("data/BTCUSDT_1h.csv"), "--output", "-o"),
    bars: int = typer.Option(3000, min=100),
    seed: int = typer.Option(42),
) -> None:
    """Generate deterministic sample data for smoke tests only."""
    frame = synthetic_ohlcv(bars, seed=seed)
    save_ohlcv(frame, output)
    console.print(f"[green]Generated {len(frame):,} candles at {output}[/green]")


@app.command("optimize")
def optimize_command(
    config: Path = typer.Option(..., "--config", "-c", exists=True, dir_okay=False),
    data: Path | None = typer.Option(None, "--data", exists=True, dir_okay=False),
    data_dir: Path | None = typer.Option(None, "--data-dir", exists=True, file_okay=False),
    parameter: list[str] = typer.Option([], "--param", help="Grid dimension, key=v1,v2. Repeat for more dimensions."),
    metric: str = typer.Option("sharpe_ratio", "--metric"),
    method: str = typer.Option("grid", "--method"),
    trials: int = typer.Option(100, min=1),
    workers: int = typer.Option(1, min=1),
    output: Path = typer.Option(Path("reports/optimization.json"), "--output", "-o"),
) -> None:
    """Run bounded grid or random search."""
    cfg, market_data = _load_config_data(config, data, data_dir)
    space = _parse_parameters(parameter)
    if not space:
        raise typer.BadParameter("At least one --param key=v1,v2 is required")
    results = optimize(cfg, market_data, space, metric=metric, method=method, n_trials=trials, workers=workers)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(
        [{"parameters": trial.parameters, "score": trial.score, "metrics": trial.metrics} for trial in results],
        indent=2, allow_nan=True,
    ), encoding="utf-8")
    console.print(f"[green]Completed {len(results)} trials. Best: {results[0].parameters} ({metric}={results[0].score:.4f})[/green]")
    console.print(f"Saved: {output}")


@app.command("walk-forward")
def walk_forward_command(
    config: Path = typer.Option(..., "--config", "-c", exists=True, dir_okay=False),
    data: Path | None = typer.Option(None, "--data", exists=True, dir_okay=False),
    data_dir: Path | None = typer.Option(None, "--data-dir", exists=True, file_okay=False),
    train_bars: int = typer.Option(1000, min=50),
    test_bars: int = typer.Option(250, min=1),
    step_bars: int | None = typer.Option(None, min=1),
    parameter: list[str] = typer.Option([], "--param"),
    workers: int = typer.Option(1, min=1),
    output: Path = typer.Option(Path("reports/walk_forward.json"), "--output", "-o"),
) -> None:
    """Optimize on past bars and score selected settings on later unseen bars."""
    cfg, market_data = _load_config_data(config, data, data_dir)
    space = _parse_parameters(parameter)
    if not space:
        space = {key: [value] for key, value in cfg.strategy.parameters.items() if isinstance(value, (int, float))}
    if not space:
        raise typer.BadParameter("No numeric strategy parameters; supply --param")
    folds = walk_forward(
        cfg, market_data, space, train_bars=train_bars, test_bars=test_bars,
        step_bars=step_bars, workers=workers,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = [{key: getattr(fold, key) for key in fold.__dataclass_fields__} for fold in folds]
    output.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    console.print(f"[green]Completed {len(folds)} folds. Saved: {output}[/green]")



@app.command("out-of-sample")
def out_of_sample_command(
    config: Path = typer.Option(..., "--config", "-c", exists=True, dir_okay=False),
    train_data: Path = typer.Option(..., "--train-data", exists=True, dir_okay=False),
    test_data: Path = typer.Option(..., "--test-data", exists=True, dir_okay=False),
    parameter: list[str] = typer.Option(
        [], "--param", help="Training search dimension, key=v1,v2. Repeat for more dimensions."
    ),
    metric: str = typer.Option("sharpe_ratio", "--metric"),
    method: str = typer.Option("grid", "--method"),
    trials: int = typer.Option(100, min=1),
    workers: int = typer.Option(1, min=1),
    output: Path = typer.Option(Path("reports/oos/comparison.json"), "--output", "-o"),
) -> None:
    """Optimize using training data only, then compare baseline and optimized on later unseen data."""
    cfg, train_frames = _load_config_data(config, train_data)
    if len(cfg.backtest.symbols) != 1:
        raise typer.BadParameter(
            "The out-of-sample CLI currently accepts one symbol. Use the Python API for multi-symbol portfolios."
        )
    symbol = cfg.backtest.symbols[0]
    space = _parse_parameters(parameter)
    if not space:
        raise typer.BadParameter("At least one --param key=v1,v2 is required.")

    # Test data is intentionally not passed through config date filtering.
    test_frames = {symbol: load_ohlcv(test_data)}
    try:
        comparison = evaluate_out_of_sample(
            config=cfg,
            train_data=train_frames,
            test_data=test_frames,
            parameter_space=space,
            metric=metric,
            method=method,
            n_trials=trials,
            workers=workers,
            seed=cfg.backtest.seed,
        )
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc

    output.parent.mkdir(parents=True, exist_ok=True)
    baseline_files = export_result(
        comparison.baseline, output.parent / "baseline", prefix="baseline"
    )
    optimized_files = export_result(
        comparison.optimized, output.parent / "optimized", prefix="optimized"
    )

    baseline_metrics = comparison.baseline.metrics
    optimized_metrics = comparison.optimized.metrics
    delta_keys = (
        "total_return_pct", "sharpe_ratio", "sortino_ratio",
        "max_drawdown_pct", "profit_factor", "win_rate_pct",
    )
    deltas = {}
    for key in delta_keys:
        baseline_value = baseline_metrics.get(key)
        optimized_value = optimized_metrics.get(key)
        if (
            isinstance(baseline_value, (int, float))
            and isinstance(optimized_value, (int, float))
            and np.isfinite(baseline_value)
            and np.isfinite(optimized_value)
        ):
            deltas[key] = float(optimized_value - baseline_value)
        else:
            deltas[key] = None

    payload = {
        "protocol": {
            "method": comparison.method,
            "selection_metric": comparison.metric,
            "training_start": comparison.train_start,
            "training_end": comparison.train_end,
            "training_rows": len(train_frames[symbol]),
            "out_of_sample_start": comparison.test_start,
            "out_of_sample_end": comparison.test_end,
            "out_of_sample_rows": len(test_frames[symbol]),
            "parameter_selection_used_out_of_sample_data": False,
            "candidate_count": len(comparison.trials),
            "seed": cfg.backtest.seed,
        },
        "selected_parameters": comparison.best_trial.parameters,
        "best_training_score": comparison.best_trial.score,
        "best_training_metrics": comparison.best_trial.metrics,
        "out_of_sample": {
            "baseline": baseline_metrics,
            "optimized": optimized_metrics,
            "optimized_minus_baseline": deltas,
        },
        "top_training_trials": [
            {"parameters": trial.parameters, "score": trial.score, "metrics": trial.metrics}
            for trial in comparison.trials[:10]
        ],
        "artifacts": {
            "baseline": [str(path) for path in baseline_files],
            "optimized": [str(path) for path in optimized_files],
        },
    }
    output.write_text(
        json.dumps(payload, indent=2, default=str, allow_nan=True),
        encoding="utf-8",
    )

    try:
        import plotly.graph_objects as go

        figure = go.Figure()
        figure.add_trace(go.Scatter(
            x=comparison.baseline.equity_curve["timestamp"],
            y=comparison.baseline.equity_curve["equity"],
            name="Baseline",
            mode="lines",
        ))
        figure.add_trace(go.Scatter(
            x=comparison.optimized.equity_curve["timestamp"],
            y=comparison.optimized.equity_curve["equity"],
            name="Optimized (selected on train only)",
            mode="lines",
        ))
        figure.update_layout(
            title="Out-of-sample equity comparison",
            xaxis_title="UTC time",
            yaxis_title=cfg.backtest.quote_currency,
            template="plotly_white",
            hovermode="x unified",
        )
        figure.write_html(output.parent / "equity_comparison.html", include_plotlyjs="cdn")
    except ImportError:
        pass

    console.print(f"[green]OOS evaluation completed:[/green] {output}")
    console.print(f"Training-selected parameters: {comparison.best_trial.parameters}")
    console.print(
        f"Baseline OOS return: {baseline_metrics['total_return_pct']:.2f}% | "
        f"Optimized OOS return: {optimized_metrics['total_return_pct']:.2f}%"
    )

def _print_metrics(metrics: dict[str, object]) -> None:
    table = Table(title="BacktestKripto Performance")
    table.add_column("Metric")
    table.add_column("Value", justify="right")
    names = (
        "initial_capital", "final_equity", "net_profit", "total_return_pct", "cagr_pct",
        "sharpe_ratio", "sortino_ratio", "max_drawdown_pct", "total_trades", "win_rate_pct",
        "profit_factor", "total_fees", "estimated_slippage_cost", "net_funding_paid", "liquidations",
    )
    for key in names:
        value = metrics.get(key)
        table.add_row(key, f"{value:,.4f}" if isinstance(value, (int, float)) else str(value))
    console.print(table)


if __name__ == "__main__":
    app()
