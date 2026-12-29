"""Performance, trade, risk, and benchmark statistics."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd


def periods_per_year(timeframe: str) -> float:
    from backtestkripto.indicators import timeframe_delta
    seconds = timeframe_delta(timeframe).total_seconds()
    return 365.0 * 24.0 * 3600.0 / seconds


def compute_metrics(equity: pd.DataFrame, trades: pd.DataFrame, initial_capital: float, timeframe: str) -> dict[str, Any]:
    if equity.empty:
        raise ValueError("Equity curve is empty")
    values = equity["equity"].astype(float)
    returns = values.pct_change().replace([np.inf, -np.inf], np.nan).dropna()
    final_equity = float(values.iloc[-1])
    total_return = final_equity / initial_capital - 1.0
    elapsed_days = max((equity.timestamp.iloc[-1] - equity.timestamp.iloc[0]).total_seconds() / 86400.0, 0.0)
    cagr = (final_equity / initial_capital) ** (365.0 / elapsed_days) - 1.0 if elapsed_days > 0 and final_equity > 0 else 0.0
    annual_factor = math.sqrt(periods_per_year(timeframe))
    std = float(returns.std(ddof=1)) if len(returns) > 1 else 0.0
    downside = returns[returns < 0]
    downside_std = float(downside.std(ddof=1)) if len(downside) > 1 else 0.0
    sharpe = float(returns.mean() / std * annual_factor) if std > 0 else 0.0
    sortino = float(returns.mean() / downside_std * annual_factor) if downside_std > 0 else 0.0
    drawdowns = values / values.cummax() - 1.0
    max_dd = float(drawdowns.min())
    pnl = trades["net_pnl"].astype(float) if not trades.empty else pd.Series(dtype=float)
    wins, losses = pnl[pnl > 0], pnl[pnl < 0]
    gross_profit, gross_loss = float(wins.sum()), float(abs(losses.sum()))
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else (float("inf") if gross_profit > 0 else 0.0)
    return {
        "initial_capital": float(initial_capital), "final_equity": final_equity,
        "net_profit": final_equity - initial_capital, "total_return_pct": total_return * 100,
        "cagr_pct": cagr * 100, "sharpe_ratio": sharpe, "sortino_ratio": sortino,
        "annualized_volatility_pct": std * periods_per_year(timeframe) ** 0.5 * 100,
        "max_drawdown_pct": max_dd * 100, "calmar_ratio": cagr / abs(max_dd) if max_dd < 0 else 0.0,
        "total_trades": int(len(trades)), "win_rate_pct": len(wins) / len(pnl) * 100 if len(pnl) else 0.0,
        "profit_factor": profit_factor, "expectancy": float(pnl.mean()) if len(pnl) else 0.0,
        "average_win": float(wins.mean()) if len(wins) else 0.0,
        "average_loss": float(losses.mean()) if len(losses) else 0.0,
        "best_trade": float(pnl.max()) if len(pnl) else 0.0,
        "worst_trade": float(pnl.min()) if len(pnl) else 0.0, "periods": int(len(equity)),
    }
