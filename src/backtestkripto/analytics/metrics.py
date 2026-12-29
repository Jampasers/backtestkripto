"""Comprehensive quantitative performance analytics and risk metrics."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from backtestkripto.core.enums import PositionSide
from backtestkripto.core.models import EquitySnapshot, Trade
from backtestkripto.utils.timeframes import periods_per_year


def _safe_float(val: float | int | np.floating[Any]) -> float:
    f = float(val)
    if math.isnan(f) or math.isinf(f):
        return 0.0
    return f


def compute_drawdown_series(equity_series: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Return (drawdown_abs, drawdown_pct) series from an equity curve."""
    if equity_series.empty:
        return pd.Series(dtype=float), pd.Series(dtype=float)
    running_max = equity_series.cummax()
    dd_abs = running_max - equity_series
    dd_pct = dd_abs / running_max.replace(0.0, np.nan)
    return dd_abs.fillna(0.0), dd_pct.fillna(0.0)


def compute_max_drawdown_duration_hours(
    timestamps: pd.Series,
    equity_series: pd.Series,
) -> float:
    """Compute longest peak-to-recovery (or peak-to-end) duration in hours."""
    if len(equity_series) < 2:
        return 0.0
    peak_val = float(equity_series.iloc[0])
    peak_time = pd.Timestamp(timestamps.iloc[0])
    max_duration_sec = 0.0

    for ts, eq in zip(timestamps, equity_series, strict=True):
        eq_f = float(eq)
        ts_p = pd.Timestamp(ts)
        if eq_f >= peak_val:
            peak_val = eq_f
            peak_time = ts_p
        else:
            dur = (ts_p - peak_time).total_seconds()
            if dur > max_duration_sec:
                max_duration_sec = dur
    return max_duration_sec / 3600.0


def compute_period_returns(
    equity_df: pd.DataFrame,
    freq: str,
) -> dict[str, float]:
    """Compute compounded returns grouped by month ('ME') or year ('YE')."""
    if equity_df.empty or len(equity_df) < 2:
        return {}
    s = equity_df.set_index("timestamp")["equity"].sort_index()
    resampled = s.resample(freq).last().dropna()
    if resampled.empty:
        return {}
    # Prepend initial equity before first period so first bucket has a valid base
    first_base = float(s.iloc[0])
    prev = first_base
    out: dict[str, float] = {}
    fmt = "%Y-%m" if freq.startswith("M") else "%Y"
    for dt, val in resampled.items():
        val_f = float(val)
        ret = (val_f - prev) / prev if prev > 0 else 0.0
        out[pd.Timestamp(dt).strftime(fmt)] = round(ret, 6)
        prev = val_f
    return out


def compute_performance_metrics(
    *,
    equity_curve: list[EquitySnapshot],
    trades: list[Trade],
    initial_capital: float,
    timeframe: str,
    risk_free_rate: float = 0.0,
) -> dict[str, Any]:
    """Calculate profitability, risk, trade statistics, and portfolio analytics.

    Annualization uses 24/7/365 crypto trading convention (`periods_per_year(timeframe)`).
    Risk-free rate is annualized (default 0.0) and converted per-period for Sharpe/Sortino.
    """
    ppy = periods_per_year(timeframe)

    if not equity_curve:
        return {
            "initial_capital": initial_capital,
            "final_equity": initial_capital,
            "net_profit": 0.0,
            "total_return": 0.0,
            "total_trades": 0,
            "annualization_periods_per_year": ppy,
            "risk_free_rate": risk_free_rate,
        }

    eq_df = pd.DataFrame(
        [
            {
                "timestamp": s.timestamp,
                "equity": s.equity,
                "cash": s.cash,
                "gross_exposure": s.gross_exposure,
                "net_exposure": s.net_exposure,
                "open_positions": s.open_positions,
            }
            for s in equity_curve
        ]
    )
    eq_series = eq_df["equity"].astype(float)
    final_equity = float(eq_series.iloc[-1])
    net_profit = final_equity - initial_capital
    total_return = net_profit / initial_capital if initial_capital > 0 else 0.0

    # Time span in years for CAGR / annualized return
    elapsed_seconds = max(
        0.0,
        (pd.Timestamp(eq_df["timestamp"].iloc[-1]) - pd.Timestamp(eq_df["timestamp"].iloc[0])).total_seconds(),
    )
    elapsed_years = elapsed_seconds / (365.0 * 86400.0)
    if elapsed_years > 1e-6 and final_equity > 0 and initial_capital > 0:
        cagr = (final_equity / initial_capital) ** (1.0 / elapsed_years) - 1.0
    else:
        cagr = 0.0
    annualized_return = cagr

    # Bar-to-bar simple returns
    returns = eq_series.pct_change().replace([np.inf, -np.inf], np.nan).dropna()
    rf_per_period = (1.0 + risk_free_rate) ** (1.0 / ppy) - 1.0 if ppy > 0 else 0.0
    excess_returns = returns - rf_per_period

    if len(returns) >= 2:
        std_ret = float(returns.std(ddof=1))
        volatility = std_ret * math.sqrt(ppy)
        sharpe_ratio = (
            float(excess_returns.mean()) / std_ret * math.sqrt(ppy) if std_ret > 1e-12 else 0.0
        )
        downside = np.minimum(0.0, excess_returns.to_numpy(dtype=float))
        downside_dev = float(np.sqrt(np.mean(downside**2)))
        sortino_ratio = (
            float(excess_returns.mean()) / downside_dev * math.sqrt(ppy)
            if downside_dev > 1e-12
            else 0.0
        )
        var_95 = float(np.percentile(returns.to_numpy(dtype=float), 5))
        tail = returns[returns <= var_95]
        cvar_95 = float(tail.mean()) if not tail.empty else var_95
    else:
        volatility = 0.0
        sharpe_ratio = 0.0
        sortino_ratio = 0.0
        var_95 = 0.0
        cvar_95 = 0.0

    dd_abs, dd_pct = compute_drawdown_series(eq_series)
    max_drawdown = float(dd_pct.max()) if not dd_pct.empty else 0.0
    max_drawdown_abs = float(dd_abs.max()) if not dd_abs.empty else 0.0
    max_dd_duration_hours = compute_max_drawdown_duration_hours(eq_df["timestamp"], eq_series)

    calmar_ratio = cagr / max_drawdown if max_drawdown > 1e-12 else 0.0
    recovery_factor = net_profit / max_drawdown_abs if max_drawdown_abs > 1e-12 else 0.0

    # Trade statistics
    total_trades = len(trades)
    pnls = [t.net_pnl for t in trades]
    wins = [t for t in trades if t.net_pnl > 0]
    losses = [t for t in trades if t.net_pnl < 0]

    gross_profit = sum(t.net_pnl for t in wins)
    gross_loss = abs(sum(t.net_pnl for t in losses))
    profit_factor = (
        gross_profit / gross_loss if gross_loss > 1e-12 else (float("inf") if gross_profit > 0 else 0.0)
    )
    win_rate = len(wins) / total_trades if total_trades > 0 else 0.0
    loss_rate = len(losses) / total_trades if total_trades > 0 else 0.0

    avg_win = gross_profit / len(wins) if wins else 0.0
    avg_loss = -gross_loss / len(losses) if losses else 0.0
    avg_trade_pnl = sum(pnls) / total_trades if total_trades > 0 else 0.0
    avg_trade_return = (
        sum(t.return_pct for t in trades) / total_trades if total_trades > 0 else 0.0
    )
    expectancy = win_rate * avg_win + loss_rate * avg_loss

    avg_holding_hours = (
        sum(t.holding_seconds for t in trades) / (3600.0 * total_trades) if total_trades > 0 else 0.0
    )

    # Consecutive wins / losses
    max_consec_wins = 0
    max_consec_losses = 0
    cur_w = 0
    cur_l = 0
    for t in trades:
        if t.net_pnl > 0:
            cur_w += 1
            cur_l = 0
            max_consec_wins = max(max_consec_wins, cur_w)
        elif t.net_pnl < 0:
            cur_l += 1
            cur_w = 0
            max_consec_losses = max(max_consec_losses, cur_l)
        else:
            cur_w = 0
            cur_l = 0

    long_trades = [t for t in trades if t.side == PositionSide.LONG]
    short_trades = [t for t in trades if t.side == PositionSide.SHORT]
    long_net_pnl = sum(t.net_pnl for t in long_trades)
    short_net_pnl = sum(t.net_pnl for t in short_trades)
    long_win_rate = (
        sum(1 for t in long_trades if t.net_pnl > 0) / len(long_trades) if long_trades else 0.0
    )
    short_win_rate = (
        sum(1 for t in short_trades if t.net_pnl > 0) / len(short_trades) if short_trades else 0.0
    )

    r_multiples = [t.r_multiple for t in trades if t.r_multiple is not None]
    avg_r_multiple = float(np.mean(r_multiples)) if r_multiples else None

    total_commission = sum(t.commission for t in trades)
    total_funding = sum(t.funding_pnl for t in trades)
    total_slippage = sum(t.slippage_cost for t in trades)

    avg_exposure_ratio = float(
        (eq_df["gross_exposure"] / eq_series.replace(0.0, np.nan)).fillna(0.0).mean()
    )

    return {
        # Profitability
        "initial_capital": _safe_float(initial_capital),
        "final_equity": _safe_float(final_equity),
        "net_profit": _safe_float(net_profit),
        "gross_profit": _safe_float(gross_profit),
        "gross_loss": _safe_float(gross_loss),
        "total_return": _safe_float(total_return),
        "annualized_return": _safe_float(annualized_return),
        "cagr": _safe_float(cagr),
        "profit_factor": 999.0 if math.isinf(profit_factor) else _safe_float(profit_factor),
        "expectancy": _safe_float(expectancy),
        "avg_trade_pnl": _safe_float(avg_trade_pnl),
        "avg_trade_return": _safe_float(avg_trade_return),
        "avg_winning_trade": _safe_float(avg_win),
        "avg_losing_trade": _safe_float(avg_loss),
        # Risk
        "max_drawdown": _safe_float(max_drawdown),
        "max_drawdown_abs": _safe_float(max_drawdown_abs),
        "max_drawdown_duration_hours": _safe_float(max_dd_duration_hours),
        "sharpe_ratio": _safe_float(sharpe_ratio),
        "sortino_ratio": _safe_float(sortino_ratio),
        "calmar_ratio": _safe_float(calmar_ratio),
        "recovery_factor": _safe_float(recovery_factor),
        "volatility": _safe_float(volatility),
        "var_95": _safe_float(var_95),
        "cvar_95": _safe_float(cvar_95),
        # Trade statistics
        "total_trades": total_trades,
        "winning_trades": len(wins),
        "losing_trades": len(losses),
        "win_rate": _safe_float(win_rate),
        "loss_rate": _safe_float(loss_rate),
        "avg_holding_hours": _safe_float(avg_holding_hours),
        "max_consecutive_wins": max_consec_wins,
        "max_consecutive_losses": max_consec_losses,
        "long_trades": len(long_trades),
        "short_trades": len(short_trades),
        "long_net_pnl": _safe_float(long_net_pnl),
        "short_net_pnl": _safe_float(short_net_pnl),
        "long_win_rate": _safe_float(long_win_rate),
        "short_win_rate": _safe_float(short_win_rate),
        "avg_r_multiple": _safe_float(avg_r_multiple) if avg_r_multiple is not None else None,
        # Costs & portfolio
        "total_commission": _safe_float(total_commission),
        "total_funding_pnl": _safe_float(total_funding),
        "total_slippage_cost": _safe_float(total_slippage),
        "avg_gross_exposure_ratio": _safe_float(avg_exposure_ratio),
        "monthly_returns": compute_period_returns(eq_df, "ME"),
        "annual_returns": compute_period_returns(eq_df, "YE"),
        # Assumptions
        "annualization_periods_per_year": _safe_float(ppy),
        "risk_free_rate": _safe_float(risk_free_rate),
        "elapsed_years": _safe_float(elapsed_years),
    }
