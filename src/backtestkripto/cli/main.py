"""Command-line interface for BacktestKripto."""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Annotated

import pandas as pd
import typer
from rich.console import Console
from rich.table import Table

from backtestkripto.__version__ import __version__
from backtestkripto.config.loader import load_config
from backtestkripto.config.schema import AppConfig, TelegramNotificationConfig
from backtestkripto.core.exceptions import BacktestKriptoError
from backtestkripto.data.providers import CCXTProvider, load_market_data
from backtestkripto.data.storage import MarketDataCache
from backtestkripto.data.validator import validate_ohlcv
from backtestkripto.engine.backtester import BacktestEngine
from backtestkripto.persistence.store import SQLiteStore
from backtestkripto.reporting.charts import build_strategy_comparison_chart
from backtestkripto.reporting.exporter import export_report_bundle, result_to_serializable_dict
from backtestkripto.reporting.telegram import TelegramNotifier
from backtestkripto.research.optimizer import run_optimization
from backtestkripto.research.walk_forward import run_walk_forward
from backtestkripto.strategies.base import StrategyRegistry
from backtestkripto.utils.logging import configure_logging

app = typer.Typer(
    name="backtest",
    help="BacktestKripto: Production-grade cryptocurrency quantitative backtesting platform.",
    no_args_is_help=True,
)
data_app = typer.Typer(help="Download, cache, and validate historical cryptocurrency market data.")
app.add_typer(data_app, name="data")
notify_app = typer.Typer(help="Test and manage outbound report notification channels.")
app.add_typer(notify_app, name="notify")

console = Console()


def _load_universe(cfg: AppConfig, *, allow_download: bool = False) -> dict[str, pd.DataFrame]:
    market_data: dict[str, pd.DataFrame] = {}
    for sym in cfg.backtest.symbols:
        local_file = cfg.backtest.data_files.get(sym)
        df = load_market_data(
            exchange=cfg.backtest.exchange,
            symbol=sym,
            timeframe=cfg.backtest.timeframe,
            market_type=cfg.backtest.market_type.value,
            start_date=cfg.backtest.start_date,
            end_date=cfg.backtest.end_date,
            data_dir=cfg.backtest.data_dir,
            local_file=local_file,
            allow_download=allow_download,
            include_funding=cfg.backtest.market_type.value in {"futures", "perpetual"},
        )
        market_data[sym] = df
    return market_data


@app.callback()
def main_callback(
    log_level: Annotated[str, typer.Option("--log-level", help="Logging verbosity.")] = "WARNING",
) -> None:
    configure_logging(log_level)


@app.command("version")
def version_cmd() -> None:
    """Print BacktestKripto software version."""
    console.print(f"backtestkripto v{__version__}")


@app.command("strategies")
def strategies_cmd() -> None:
    """List all registered trading strategies."""
    table = Table(title="Registered Strategies")
    table.add_column("Name", style="cyan")
    table.add_column("Version")
    table.add_column("Description")
    for name in StrategyRegistry.list_strategies():
        strat = StrategyRegistry.create(name)
        meta = strat.metadata()
        table.add_row(meta.name, meta.version, meta.description)
    console.print(table)


@data_app.command("download")
def data_download(
    exchange: Annotated[str, typer.Option("--exchange", help="Exchange ID (binance, bybit, okx, ...).")] = "binance",
    symbol: Annotated[str, typer.Option("--symbol", help="Trading pair symbol, e.g. BTC/USDT.")] = "BTC/USDT",
    timeframe: Annotated[str, typer.Option("--timeframe", help="Candle timeframe, e.g. 1h, 4h, 1d.")] = "1h",
    start_date: Annotated[str | None, typer.Option("--start", help="UTC start date ISO string.")] = "2024-01-01",
    end_date: Annotated[str | None, typer.Option("--end", help="UTC end date ISO string.")] = None,
    market_type: Annotated[str, typer.Option("--market-type", help="spot, futures, or perpetual.")] = "spot",
    data_dir: Annotated[str, typer.Option("--data-dir", help="Local Parquet cache directory.")] = "data/cache",
    include_funding: Annotated[bool, typer.Option("--include-funding", help="Download historical funding rates.")] = False,
) -> None:
    """Download and cache historical OHLCV data from a CCXT-compatible exchange."""
    try:
        cache = MarketDataCache(data_dir)
        provider = CCXTProvider(exchange_id=exchange, market_type=market_type, cache=cache)
        with console.status(f"Downloading {symbol} ({timeframe}) from {exchange}..."):
            df = provider.fetch_ohlcv(
                symbol,
                timeframe,
                start_date=start_date,
                end_date=end_date,
                include_funding=include_funding,
                use_cache=True,
            )
        report = validate_ohlcv(df, symbol=symbol, timeframe=timeframe)
        saved_path = cache.dataset_path(exchange, symbol, timeframe, market_type)
        console.print(
            f"[green]Downloaded {len(df):,} candles[/green] -> {saved_path} "
            f"(valid={report.is_valid}, gaps={len(report.gaps)})"
        )
        for w in report.warnings:
            console.print(f"[yellow]Warning:[/yellow] {w}")
        for e in report.errors:
            console.print(f"[red]Error:[/red] {e}")
    except BacktestKriptoError as exc:
        console.print(f"[red]Download failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc


@data_app.command("validate")
def data_validate(
    config: Annotated[Path, typer.Option("--config", help="Path to YAML/JSON backtest configuration.")],
) -> None:
    """Validate historical datasets referenced by a configuration file."""
    try:
        cfg = load_config(config)
        market_data = _load_universe(cfg, allow_download=False)
        any_invalid = False
        table = Table(title="Data Integrity Validation")
        table.add_column("Symbol", style="cyan")
        table.add_column("Rows", justify="right")
        table.add_column("Duplicates", justify="right")
        table.add_column("Missing Bars", justify="right")
        table.add_column("Invalid OHLC", justify="right")
        table.add_column("Status")

        for sym, df in market_data.items():
            rep = validate_ohlcv(df, symbol=sym, timeframe=cfg.backtest.timeframe)
            status = "[green]PASS[/green]" if rep.is_valid else "[red]FAIL[/red]"
            if not rep.is_valid:
                any_invalid = True
            table.add_row(
                sym,
                f"{rep.total_rows:,}",
                str(rep.duplicate_timestamps),
                str(rep.missing_timestamps),
                str(rep.invalid_ohlc_rows),
                status,
            )
            for w in rep.warnings:
                console.print(f"[yellow][{sym}] {w}[/yellow]")
            for e in rep.errors:
                console.print(f"[red][{sym}] {e}[/red]")

        console.print(table)
        if any_invalid:
            raise typer.Exit(code=2)
    except BacktestKriptoError as exc:
        console.print(f"[red]Validation failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc


@app.command("run")
def run_cmd(
    config: Annotated[Path, typer.Option("--config", help="Path to YAML/JSON backtest configuration.")],
    download: Annotated[bool, typer.Option("--download", help="Download missing data automatically.")] = False,
    report_dir: Annotated[Path | None, typer.Option("--report-dir", help="Optional directory to export HTML/JSON/CSV/Parquet reports.")] = None,
    notify_telegram: Annotated[bool, typer.Option("--notify-telegram", help="Send summary and report attachment to Telegram.")] = False,
) -> None:
    """Execute a historical backtest and persist results to SQLite."""
    try:
        cfg = load_config(config)
        market_data = _load_universe(cfg, allow_download=download)

        with console.status(f"Running backtest '{cfg.backtest.name}'..."):
            engine = BacktestEngine(cfg)
            result = engine.run(market_data)
            store = SQLiteStore(cfg.backtest.db_path)
            store.save_run(result)

        m = result.metrics
        table = Table(title=f"Backtest Summary — {cfg.backtest.name} ({result.run_id})")
        table.add_column("Metric", style="cyan")
        table.add_column("Value", justify="right")
        table.add_row("Run ID", result.run_id)
        table.add_row("Strategy", f"{result.strategy_name} ({cfg.strategy.mode.value})")
        table.add_row("Initial Capital", f"{cfg.backtest.initial_capital:,.2f} {cfg.backtest.quote_currency}")
        table.add_row("Final Equity", f"{m['final_equity']:,.2f} {cfg.backtest.quote_currency}")
        table.add_row("Total Return", f"{m['total_return'] * 100:+.2f}%")
        table.add_row("CAGR", f"{m['cagr'] * 100:+.2f}%")
        table.add_row("Sharpe Ratio", f"{m['sharpe_ratio']:.3f}")
        table.add_row("Sortino Ratio", f"{m['sortino_ratio']:.3f}")
        table.add_row("Max Drawdown", f"{m['max_drawdown'] * 100:.2f}%")
        table.add_row("Profit Factor", f"{m['profit_factor']:.3f}")
        table.add_row("Win Rate", f"{m['win_rate'] * 100:.2f}%")
        table.add_row("Total Trades", str(m["total_trades"]))
        table.add_row("Total Commission", f"{m['total_commission']:,.2f}")
        console.print(table)

        should_notify = notify_telegram or cfg.notifications.telegram.enabled
        run_dict = result_to_serializable_dict(result)
        written: dict[str, Path] = {}
        effective_report_dir = report_dir or (Path("reports") if should_notify else None)

        if effective_report_dir is not None:
            written = export_report_bundle(
                run_dict,
                effective_report_dir,
                market_data=result.market_data,
                indicator_data=result.indicator_data,
            )
            if report_dir is not None:
                console.print(f"[green]Reports exported:[/green] {', '.join(str(p) for p in written.values())}")

        if should_notify:
            notifier = TelegramNotifier(cfg.notifications.telegram)
            notifier.send_backtest_report(run_dict, written)
            console.print("[green]Telegram notification sent successfully.[/green]")
    except BacktestKriptoError as exc:
        console.print(f"[red]Backtest failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc


@app.command("optimize")
def optimize_cmd(
    config: Annotated[Path, typer.Option("--config", help="Path to YAML/JSON backtest configuration.")],
    top_k: Annotated[int, typer.Option("--top", help="Number of top parameter sets to display.")] = 10,
) -> None:
    """Optimize strategy parameters using Grid, Random, or Bayesian search."""
    try:
        cfg = load_config(config)
        market_data = _load_universe(cfg, allow_download=False)
        with console.status(
            f"Optimizing '{cfg.strategy.name}' via {cfg.optimization.method} on {cfg.optimization.metric}..."
        ):
            opt_res = run_optimization(config=cfg, market_data=market_data)

        opt_id = f"opt_{uuid.uuid4().hex[:8]}"
        store = SQLiteStore(cfg.backtest.db_path)
        store.save_optimization(
            opt_id=opt_id,
            strategy_name=cfg.strategy.name,
            method=opt_res.method,
            metric=opt_res.metric,
            config_snapshot=cfg.model_dump(mode="json"),
            trials=[
                {"trial_id": t.trial_id, "parameters": t.parameters, "score": t.score}
                for t in opt_res.trials
            ],
        )

        table = Table(title=f"Optimization Results ({opt_res.method}, metric={opt_res.metric})")
        table.add_column("Rank", justify="right")
        table.add_column("Score", justify="right")
        table.add_column("Return", justify="right")
        table.add_column("Max DD", justify="right")
        table.add_column("Trades", justify="right")
        table.add_column("Parameters")

        for rank, trial in enumerate(opt_res.trials[:top_k], start=1):
            table.add_row(
                str(rank),
                f"{trial.score:.4f}",
                f"{trial.metrics.get('total_return', 0.0) * 100:+.2f}%",
                f"{trial.metrics.get('max_drawdown', 0.0) * 100:.2f}%",
                str(trial.metrics.get("total_trades", 0)),
                json.dumps(trial.parameters),
            )
        console.print(table)
    except BacktestKriptoError as exc:
        console.print(f"[red]Optimization failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc


@app.command("walk-forward")
def walk_forward_cmd(
    config: Annotated[Path, typer.Option("--config", help="Path to YAML/JSON backtest configuration.")],
) -> None:
    """Run rolling or anchored walk-forward validation with strict OOS isolation."""
    try:
        cfg = load_config(config)
        market_data = _load_universe(cfg, allow_download=False)
        with console.status(f"Running {cfg.walk_forward.mode} walk-forward analysis..."):
            wf_res = run_walk_forward(config=cfg, market_data=market_data)

        table = Table(title=f"Walk-Forward Analysis ({wf_res.mode}, metric={wf_res.metric})")
        table.add_column("Window", justify="right")
        table.add_column("OOS Period")
        table.add_column("IS Score", justify="right")
        table.add_column("OOS Score", justify="right")
        table.add_column("OOS Return", justify="right")
        table.add_column("Selected Params")

        for w in wf_res.windows:
            table.add_row(
                str(w.window_id),
                f"{w.out_of_sample_start[:10]} -> {w.out_of_sample_end[:10]}",
                f"{w.in_sample_score:.3f}",
                f"{w.out_of_sample_score:.3f}",
                f"{w.out_of_sample_metrics.get('total_return', 0.0) * 100:+.2f}%",
                json.dumps(w.selected_parameters),
            )
        console.print(table)
        agg = wf_res.aggregate_oos_metrics
        console.print(
            f"[bold]Aggregate OOS:[/bold] Return={agg.get('total_return', 0.0) * 100:+.2f}%, "
            f"Sharpe={agg.get('sharpe_ratio', 0.0):.3f}, "
            f"MaxDD={agg.get('max_drawdown', 0.0) * 100:.2f}%, "
            f"Trades={agg.get('total_trades', 0)}"
        )
    except BacktestKriptoError as exc:
        console.print(f"[red]Walk-forward failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc


@app.command("report")
def report_cmd(
    run_id: Annotated[str, typer.Option("--run-id", help="Persisted backtest Run ID.")],
    db_path: Annotated[Path, typer.Option("--db", help="SQLite results database path.")] = Path("backtest_results.db"),
    output_dir: Annotated[Path, typer.Option("--output-dir", help="Output directory for report files.")] = Path("reports"),
    notify_telegram: Annotated[bool, typer.Option("--notify-telegram", help="Send generated report to Telegram.")] = False,
    chat_id: Annotated[str | None, typer.Option("--chat-id", help="Optional Telegram chat ID override.")] = None,
) -> None:
    """Generate HTML, JSON, CSV, and Parquet reports for a persisted run."""
    try:
        store = SQLiteStore(db_path)
        run_data = store.get_run(run_id)
        written = export_report_bundle(run_data, output_dir)
        for fmt, path in written.items():
            console.print(f"[green]{fmt}:[/green] {path}")
        if notify_telegram:
            tg_cfg = TelegramNotificationConfig(enabled=True, chat_id=chat_id)
            TelegramNotifier(tg_cfg).send_backtest_report(run_data, written)
            console.print("[green]Telegram report sent successfully.[/green]")
    except BacktestKriptoError as exc:
        console.print(f"[red]Report generation failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc


@app.command("compare")
def compare_cmd(
    runs: Annotated[list[str], typer.Option("--runs", help="Two or more Run IDs to compare.")],
    db_path: Annotated[Path, typer.Option("--db", help="SQLite results database path.")] = Path("backtest_results.db"),
    output_html: Annotated[Path | None, typer.Option("--output-html", help="Optional path for interactive comparison chart.")] = None,
) -> None:
    """Compare performance metrics and equity curves across multiple runs."""
    try:
        store = SQLiteStore(db_path)
        loaded = [store.get_run(rid) for rid in runs]

        table = Table(title="Strategy Run Comparison")
        table.add_column("Run ID", style="cyan")
        table.add_column("Name")
        table.add_column("Strategy")
        table.add_column("Return", justify="right")
        table.add_column("Sharpe", justify="right")
        table.add_column("Sortino", justify="right")
        table.add_column("Max DD", justify="right")
        table.add_column("Profit Factor", justify="right")
        table.add_column("Trades", justify="right")

        for r in loaded:
            m = r["metrics"]
            table.add_row(
                r["run_id"],
                r["name"],
                r["strategy_name"],
                f"{m.get('total_return', 0.0) * 100:+.2f}%",
                f"{m.get('sharpe_ratio', 0.0):.3f}",
                f"{m.get('sortino_ratio', 0.0):.3f}",
                f"{m.get('max_drawdown', 0.0) * 100:.2f}%",
                f"{m.get('profit_factor', 0.0):.2f}",
                str(m.get("total_trades", 0)),
            )
        console.print(table)

        if output_html is not None:
            fig = build_strategy_comparison_chart(loaded)
            output_html.parent.mkdir(parents=True, exist_ok=True)
            fig.write_html(str(output_html))
            console.print(f"[green]Comparison chart saved to:[/green] {output_html}")
    except BacktestKriptoError as exc:
        console.print(f"[red]Comparison failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc


@app.command("runs")
def list_runs_cmd(
    db_path: Annotated[Path, typer.Option("--db", help="SQLite results database path.")] = Path("backtest_results.db"),
    limit: Annotated[int, typer.Option("--limit", help="Maximum rows to display.")] = 20,
) -> None:
    """List persisted backtest runs in the SQLite database."""
    store = SQLiteStore(db_path)
    items = store.list_runs(limit=limit)
    table = Table(title="Persisted Backtest Runs")
    table.add_column("Run ID", style="cyan")
    table.add_column("Created")
    table.add_column("Name")
    table.add_column("Strategy")
    table.add_column("Return", justify="right")
    table.add_column("Sharpe", justify="right")
    table.add_column("Trades", justify="right")
    for item in items:
        table.add_row(
            item["run_id"],
            item["created_at"][:19],
            item["name"],
            item["strategy_name"],
            f"{item['total_return'] * 100:+.2f}%",
            f"{item['sharpe_ratio']:.3f}",
            str(item["total_trades"]),
        )
    console.print(table)



@notify_app.command("telegram-test")
def notify_telegram_test(
    chat_id: Annotated[str | None, typer.Option("--chat-id", help="Optional Telegram chat ID override.")] = None,
    message: Annotated[str, typer.Option("--message", help="Test message text.")] = "BacktestKripto Telegram notification test successful.",
) -> None:
    """Send a test message to verify TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID."""
    try:
        tg_cfg = TelegramNotificationConfig(enabled=True, chat_id=chat_id)
        TelegramNotifier(tg_cfg).send_message(message)
        console.print("[green]Telegram test message delivered.[/green]")
    except BacktestKriptoError as exc:
        console.print(f"[red]Telegram test failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc


if __name__ == "__main__":
    app()
