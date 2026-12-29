"""Interactive Plotly visualization charts for backtest reports."""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def build_equity_and_drawdown_chart(
    equity_curve: list[dict[str, Any]],
    benchmark: dict[str, Any] | None = None,
) -> go.Figure:
    """Create interactive dual-panel Equity Curve (+ Benchmark) and Drawdown chart."""
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        row_heights=[0.7, 0.3],
        subplot_titles=("Portfolio Equity Curve", "Drawdown (%)"),
    )
    if equity_curve:
        ts = [e["timestamp"] for e in equity_curve]
        eq = [e["equity"] for e in equity_curve]
        dd = [-100.0 * float(e.get("drawdown_pct", 0.0)) for e in equity_curve]

        fig.add_trace(
            go.Scatter(x=ts, y=eq, name="Strategy Equity", line={"color": "#2563eb", "width": 2}),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=ts,
                y=dd,
                name="Drawdown %",
                fill="tozeroy",
                line={"color": "#dc2626", "width": 1.5},
            ),
            row=2,
            col=1,
        )

    if benchmark and benchmark.get("equity_curve"):
        b_ts = [b["timestamp"] for b in benchmark["equity_curve"]]
        b_eq = [b["equity"] for b in benchmark["equity_curve"]]
        fig.add_trace(
            go.Scatter(
                x=b_ts,
                y=b_eq,
                name=f"Buy & Hold ({benchmark.get('symbol', 'Benchmark')})",
                line={"color": "#64748b", "width": 1.5, "dash": "dot"},
            ),
            row=1,
            col=1,
        )

    fig.update_layout(
        template="plotly_white",
        height=560,
        margin={"l": 50, "r": 25, "t": 50, "b": 40},
        legend={"orientation": "h", "y": 1.06},
    )
    return fig


def build_monthly_returns_chart(monthly_returns: dict[str, float]) -> go.Figure:
    """Create monthly returns bar chart."""
    fig = go.Figure()
    if monthly_returns:
        months = list(monthly_returns.keys())
        vals = [100.0 * v for v in monthly_returns.values()]
        colors = ["#16a34a" if v >= 0 else "#dc2626" for v in vals]
        fig.add_trace(go.Bar(x=months, y=vals, marker_color=colors, name="Monthly Return (%)"))
    fig.update_layout(
        title="Monthly Returns (%)",
        template="plotly_white",
        height=340,
        yaxis_title="Return (%)",
        margin={"l": 50, "r": 25, "t": 45, "b": 40},
    )
    return fig


def build_exposure_chart(equity_curve: list[dict[str, Any]]) -> go.Figure:
    """Create portfolio gross/net exposure over time chart."""
    fig = go.Figure()
    if equity_curve:
        ts = [e["timestamp"] for e in equity_curve]
        gross = [e.get("gross_exposure", 0.0) for e in equity_curve]
        net = [e.get("net_exposure", 0.0) for e in equity_curve]
        fig.add_trace(go.Scatter(x=ts, y=gross, name="Gross Exposure", line={"color": "#0284c7"}))
        fig.add_trace(go.Scatter(x=ts, y=net, name="Net Exposure", line={"color": "#7c3aed"}))
    fig.update_layout(
        title="Portfolio Exposure Over Time",
        template="plotly_white",
        height=320,
        yaxis_title="Exposure (Quote)",
        margin={"l": 50, "r": 25, "t": 45, "b": 40},
    )
    return fig


def build_candlestick_trades_chart(
    ohlcv: pd.DataFrame,
    trades: list[dict[str, Any]],
    indicators: pd.DataFrame | None = None,
    symbol: str = "",
) -> go.Figure:
    """Create interactive candlestick chart overlaid with indicator lines and trade entries/exits."""
    fig = go.Figure()
    if not ohlcv.empty:
        # Cap candlestick points for browser responsiveness on very long histories
        plot_df = ohlcv.tail(1500)
        fig.add_trace(
            go.Candlestick(
                x=plot_df["timestamp"],
                open=plot_df["open"],
                high=plot_df["high"],
                low=plot_df["low"],
                close=plot_df["close"],
                name=symbol or "OHLCV",
            )
        )
        if indicators is not None and not indicators.empty:
            ind_tail = indicators.loc[plot_df.index]
            price_scale_min = float(plot_df["low"].min()) * 0.5
            price_scale_max = float(plot_df["high"].max()) * 1.5
            for col in ind_tail.columns:
                series = ind_tail[col].dropna()
                if series.empty:
                    continue
                if float(series.min()) >= price_scale_min and float(series.max()) <= price_scale_max:
                    fig.add_trace(
                        go.Scatter(
                            x=plot_df["timestamp"],
                            y=ind_tail[col],
                            name=col,
                            line={"width": 1.3},
                        )
                    )

    sym_trades = [t for t in trades if not symbol or t.get("symbol") == symbol]
    if sym_trades:
        fig.add_trace(
            go.Scatter(
                x=[t["entry_time"] for t in sym_trades],
                y=[t["entry_price"] for t in sym_trades],
                mode="markers",
                name="Entry",
                marker={"symbol": "triangle-up", "size": 10, "color": "#16a34a"},
            )
        )
        fig.add_trace(
            go.Scatter(
                x=[t["exit_time"] for t in sym_trades],
                y=[t["exit_price"] for t in sym_trades],
                mode="markers",
                name="Exit",
                marker={"symbol": "triangle-down", "size": 10, "color": "#dc2626"},
            )
        )

    fig.update_layout(
        title=f"Price Action, Indicators & Trades ({symbol})" if symbol else "Trades",
        template="plotly_white",
        xaxis_rangeslider_visible=False,
        height=480,
        margin={"l": 50, "r": 25, "t": 45, "b": 40},
    )
    return fig


def build_strategy_comparison_chart(runs: list[dict[str, Any]]) -> go.Figure:
    """Compare normalized equity curves across multiple persisted backtest runs."""
    fig = go.Figure()
    for run in runs:
        eq = run.get("equity_curve", [])
        if not eq:
            continue
        base = float(eq[0]["equity"]) or 1.0
        ts = [e["timestamp"] for e in eq]
        norm = [100.0 * (float(e["equity"]) / base - 1.0) for e in eq]
        label = f"{run.get('name', run['run_id'])} ({run['run_id'][:12]})"
        fig.add_trace(go.Scatter(x=ts, y=norm, name=label))
    fig.update_layout(
        title="Multi-Strategy Cumulative Return Comparison (%)",
        template="plotly_white",
        height=460,
        yaxis_title="Cumulative Return (%)",
        margin={"l": 50, "r": 25, "t": 45, "b": 40},
    )
    return fig
