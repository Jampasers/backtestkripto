"""Portable JSON/CSV/HTML report export."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pandas as pd

from backtestkripto.engine import BacktestResult


def export_result(result: BacktestResult, output_dir: str | Path, *, prefix: str = "backtest") -> list[Path]:
    folder = Path(output_dir)
    folder.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    summary = folder / f"{prefix}_summary.json"
    summary.write_text(
        json.dumps(_sanitize_json(result.summary()), indent=2, default=_json_default, allow_nan=False),
        encoding="utf-8",
    )
    written.append(summary)
    for name, frame in (("equity", result.equity_curve), ("trades", result.trades), ("orders", result.orders)):
        path = folder / f"{prefix}_{name}.csv"
        frame.to_csv(path, index=False)
        written.append(path)
    try:
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots

        figure = make_subplots(
            rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
            row_heights=[0.72, 0.28], subplot_titles=("Portfolio equity", "Drawdown"),
        )
        equity = result.equity_curve
        figure.add_trace(go.Scatter(x=equity.timestamp, y=equity.equity, name="Equity", mode="lines"), row=1, col=1)
        drawdown = (equity.equity / equity.equity.cummax() - 1.0) * 100
        figure.add_trace(go.Scatter(x=equity.timestamp, y=drawdown, name="Drawdown %", fill="tozeroy"), row=2, col=1)
        figure.update_layout(title=f"BacktestKripto — {result.metrics['strategy']}", template="plotly_white", height=850, hovermode="x unified")
        html = folder / f"{prefix}_report.html"
        figure.write_html(html, include_plotlyjs="cdn")
        written.append(html)
    except ImportError:
        pass
    return written


def _sanitize_json(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _sanitize_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_json(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return "Infinity" if value > 0 else "-Infinity" if value < 0 else None
    return value


def _json_default(value: Any) -> Any:
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if hasattr(value, "item"):
        return value.item()
    if hasattr(value, "isoformat"):
        return value.isoformat()
    raise TypeError(f"Cannot serialize {type(value).__name__}")
