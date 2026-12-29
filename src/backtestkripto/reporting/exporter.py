"""Report exporters: interactive HTML, JSON, CSV, and Parquet."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

import pandas as pd

from backtestkripto.engine.backtester import BacktestResult
from backtestkripto.reporting.charts import (
    build_candlestick_trades_chart,
    build_equity_and_drawdown_chart,
    build_exposure_chart,
    build_monthly_returns_chart,
)


def result_to_serializable_dict(result: BacktestResult) -> dict[str, Any]:
    """Convert an in-memory BacktestResult into the canonical report dictionary."""
    return {
        "run_id": result.run_id,
        "created_at": result.created_at.isoformat(),
        "name": result.config.backtest.name,
        "strategy_name": result.strategy_name,
        "strategy_version": result.strategy_version,
        "exchange": result.config.backtest.exchange,
        "market_type": result.config.backtest.market_type.value,
        "symbols": result.config.backtest.symbols,
        "timeframe": result.config.backtest.timeframe,
        "initial_capital": result.config.backtest.initial_capital,
        "final_equity": result.metrics.get("final_equity", result.config.backtest.initial_capital),
        "seed": result.seed,
        "software_version": result.software_version,
        "config": result.config.model_dump(mode="json"),
        "dataset_fingerprints": result.dataset_fingerprints,
        "validation": {sym: rep.to_dict() for sym, rep in result.validation_reports.items()},
        "metrics": result.metrics,
        "benchmark": result.benchmark,
        "benchmark_comparison": result.benchmark_comparison,
        "trades": [
            {
                "trade_id": t.trade_id,
                "position_id": t.position_id,
                "symbol": t.symbol,
                "side": t.side.value,
                "entry_time": t.entry_time.isoformat(),
                "exit_time": t.exit_time.isoformat(),
                "entry_price": t.entry_price,
                "exit_price": t.exit_price,
                "quantity": t.quantity,
                "gross_pnl": t.gross_pnl,
                "commission": t.commission,
                "funding_pnl": t.funding_pnl,
                "slippage_cost": t.slippage_cost,
                "net_pnl": t.net_pnl,
                "return_pct": t.return_pct,
                "r_multiple": t.r_multiple,
                "holding_seconds": t.holding_seconds,
                "exit_reason": t.exit_reason,
                "is_partial": t.is_partial,
                "leverage": t.leverage,
            }
            for t in result.trades
        ],
        "equity_curve": [
            {
                "timestamp": s.timestamp.isoformat(),
                "cash": s.cash,
                "equity": s.equity,
                "unrealized_pnl": s.unrealized_pnl,
                "realized_pnl": s.realized_pnl,
                "margin_used": s.margin_used,
                "gross_exposure": s.gross_exposure,
                "net_exposure": s.net_exposure,
                "open_positions": s.open_positions,
                "drawdown": s.drawdown,
                "drawdown_pct": s.drawdown_pct,
            }
            for s in result.equity_curve
        ],
    }


def export_report_bundle(
    run_data: dict[str, Any],
    output_dir: str | Path,
    *,
    market_data: dict[str, pd.DataFrame] | None = None,
    indicator_data: dict[str, pd.DataFrame] | None = None,
    formats: tuple[str, ...] = ("html", "json", "csv", "parquet"),
) -> dict[str, Path]:
    """Generate and write HTML, JSON, CSV, and Parquet report artifacts for a run."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_id = run_data["run_id"]
    written: dict[str, Path] = {}

    if "json" in formats:
        json_path = out_dir / f"{run_id}_report.json"
        json_path.write_text(json.dumps(run_data, indent=2, default=str), encoding="utf-8")
        written["json"] = json_path

    trades_df = pd.DataFrame(run_data.get("trades", []))
    equity_df = pd.DataFrame(run_data.get("equity_curve", []))

    if "csv" in formats:
        trades_csv = out_dir / f"{run_id}_trades.csv"
        equity_csv = out_dir / f"{run_id}_equity.csv"
        trades_df.to_csv(trades_csv, index=False)
        equity_df.to_csv(equity_csv, index=False)
        written["trades_csv"] = trades_csv
        written["equity_csv"] = equity_csv

    if "parquet" in formats:
        trades_pq = out_dir / f"{run_id}_trades.parquet"
        equity_pq = out_dir / f"{run_id}_equity.parquet"
        if not trades_df.empty:
            trades_df.to_parquet(trades_pq, index=False)
            written["trades_parquet"] = trades_pq
        if not equity_df.empty:
            equity_df.to_parquet(equity_pq, index=False)
            written["equity_parquet"] = equity_pq

    if "html" in formats:
        html_path = out_dir / f"{run_id}_report.html"
        html_content = _render_html_report(
            run_data,
            market_data=market_data,
            indicator_data=indicator_data,
        )
        html_path.write_text(html_content, encoding="utf-8")
        written["html"] = html_path

    return written


def _render_html_report(
    run_data: dict[str, Any],
    *,
    market_data: dict[str, pd.DataFrame] | None = None,
    indicator_data: dict[str, pd.DataFrame] | None = None,
) -> str:
    metrics = run_data.get("metrics", {})
    config = run_data.get("config", {})
    validation = run_data.get("validation", {})
    trades = run_data.get("trades", [])
    equity_curve = run_data.get("equity_curve", [])
    benchmark = run_data.get("benchmark", {})

    eq_fig = build_equity_and_drawdown_chart(equity_curve, benchmark)
    monthly_fig = build_monthly_returns_chart(metrics.get("monthly_returns", {}))
    exp_fig = build_exposure_chart(equity_curve)

    eq_html = eq_fig.to_html(full_html=False, include_plotlyjs="cdn")
    monthly_html = monthly_fig.to_html(full_html=False, include_plotlyjs=False)
    exp_html = exp_fig.to_html(full_html=False, include_plotlyjs=False)

    candle_html = ""
    if market_data:
        first_sym = next(iter(market_data))
        c_fig = build_candlestick_trades_chart(
            market_data[first_sym],
            trades,
            indicators=indicator_data.get(first_sym) if indicator_data else None,
            symbol=first_sym,
        )
        candle_html = f"<section><h2>Price Action & Trade Signals</h2>{c_fig.to_html(full_html=False, include_plotlyjs=False)}</section>"

    def _fmt_pct(v: Any) -> str:
        return f"{float(v) * 100:.2f}%" if v is not None else "N/A"

    def _fmt_num(v: Any) -> str:
        return f"{float(v):,.2f}" if v is not None else "N/A"

    warnings_list: list[str] = []
    for sym, rep in validation.items():
        for w in rep.get("warnings", []):
            warnings_list.append(f"[{sym}] {w}")
        for e in rep.get("errors", []):
            warnings_list.append(f"[{sym} ERROR] {e}")
    warnings_html = (
        "<ul>" + "".join(f"<li>{html.escape(w)}</li>" for w in warnings_list) + "</ul>"
        if warnings_list
        else "<p>No data validation warnings.</p>"
    )

    trade_rows = "".join(
        "<tr>"
        f"<td>{html.escape(str(t.get('trade_id', '')))}</td>"
        f"<td>{html.escape(str(t.get('symbol', '')))}</td>"
        f"<td>{html.escape(str(t.get('side', '')))}</td>"
        f"<td>{html.escape(str(t.get('entry_time', ''))[:19])}</td>"
        f"<td>{html.escape(str(t.get('exit_time', ''))[:19])}</td>"
        f"<td>{float(t.get('entry_price', 0)):,.2f}</td>"
        f"<td>{float(t.get('exit_price', 0)):,.2f}</td>"
        f"<td>{float(t.get('quantity', 0)):.5f}</td>"
        f"<td>{float(t.get('net_pnl', 0)):+,.2f}</td>"
        f"<td>{html.escape(str(t.get('exit_reason', '')))}</td>"
        "</tr>"
        for t in trades[:200]
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>Backtest Report — {html.escape(str(run_data.get('name', run_data['run_id'])))}</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 24px; color: #0f172a; background: #f8fafc; }}
    .container {{ max-width: 1200px; margin: 0 auto; background: #ffffff; padding: 28px; border-radius: 10px; box-shadow: 0 1px 4px rgba(0,0,0,0.08); }}
    h1, h2 {{ color: #0f172a; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 12px; margin: 16px 0; }}
    .card {{ background: #f1f5f9; border-radius: 8px; padding: 12px 14px; }}
    .card .label {{ font-size: 12px; color: #475569; text-transform: uppercase; }}
    .card .value {{ font-size: 20px; font-weight: 700; margin-top: 4px; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 13px; margin-top: 12px; }}
    th, td {{ border-bottom: 1px solid #e2e8f0; padding: 8px; text-align: left; }}
    th {{ background: #f8fafc; }}
    pre {{ background: #0f172a; color: #e2e8f0; padding: 14px; border-radius: 8px; overflow-x: auto; font-size: 12px; }}
    section {{ margin-top: 28px; }}
  </style>
</head>
<body>
<div class="container">
  <h1>{html.escape(str(run_data.get('name', 'Backtest Report')))}</h1>
  <p><strong>Run ID:</strong> {html.escape(str(run_data['run_id']))} |
     <strong>Strategy:</strong> {html.escape(str(run_data.get('strategy_name')))} v{html.escape(str(run_data.get('strategy_version', '1.0.0')))} |
     <strong>Exchange:</strong> {html.escape(str(run_data.get('exchange')))} ({html.escape(str(run_data.get('market_type')))}) |
     <strong>Timeframe:</strong> {html.escape(str(run_data.get('timeframe')))} |
     <strong>Seed:</strong> {run_data.get('seed')} |
     <strong>Software:</strong> v{html.escape(str(run_data.get('software_version', '')))}</p>

  <div class="grid">
    <div class="card"><div class="label">Total Return</div><div class="value">{_fmt_pct(metrics.get('total_return'))}</div></div>
    <div class="card"><div class="label">CAGR</div><div class="value">{_fmt_pct(metrics.get('cagr'))}</div></div>
    <div class="card"><div class="label">Sharpe Ratio</div><div class="value">{_fmt_num(metrics.get('sharpe_ratio'))}</div></div>
    <div class="card"><div class="label">Sortino Ratio</div><div class="value">{_fmt_num(metrics.get('sortino_ratio'))}</div></div>
    <div class="card"><div class="label">Max Drawdown</div><div class="value">{_fmt_pct(metrics.get('max_drawdown'))}</div></div>
    <div class="card"><div class="label">Profit Factor</div><div class="value">{_fmt_num(metrics.get('profit_factor'))}</div></div>
    <div class="card"><div class="label">Win Rate</div><div class="value">{_fmt_pct(metrics.get('win_rate'))}</div></div>
    <div class="card"><div class="label">Total Trades</div><div class="value">{metrics.get('total_trades', 0)}</div></div>
  </div>

  <section><h2>Equity & Drawdown</h2>{eq_html}</section>
  {candle_html}
  <section><h2>Monthly Returns</h2>{monthly_html}</section>
  <section><h2>Portfolio Exposure</h2>{exp_html}</section>

  <section>
    <h2>Data Integrity & Validation Warnings</h2>
    {warnings_html}
    <p><strong>Dataset Fingerprints (SHA-256):</strong> <code>{html.escape(json.dumps(run_data.get('dataset_fingerprints', {})))}</code></p>
  </section>

  <section>
    <h2>Trade History (First 200)</h2>
    <table>
      <thead><tr><th>ID</th><th>Symbol</th><th>Side</th><th>Entry</th><th>Exit</th><th>Entry Px</th><th>Exit Px</th><th>Qty</th><th>Net PnL</th><th>Reason</th></tr></thead>
      <tbody>{trade_rows}</tbody>
    </table>
  </section>

  <section>
    <h2>Configuration & Execution Assumptions</h2>
    <pre>{html.escape(json.dumps(config, indent=2))}</pre>
  </section>
</div>
</body>
</html>"""
