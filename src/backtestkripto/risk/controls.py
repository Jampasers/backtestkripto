"""Active risk management controls enforced by the backtesting engine."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime

import numpy as np
import pandas as pd

from backtestkripto.config.schema import RiskSectionConfig
from backtestkripto.core.models import Position


@dataclass(slots=True)
class RiskDecision:
    """Result of evaluating a proposed order against active risk limits."""

    approved: bool
    reason: str = ""
    adjusted_quantity: float | None = None


class RiskManager:
    """Enforces portfolio-level and trade-level risk limits during backtest execution."""

    def __init__(self, config: RiskSectionConfig) -> None:
        self.config = config
        self._current_day: date | None = None
        self._day_start_equity: float | None = None
        self.halted: bool = False
        self.halt_reason: str = ""

    def on_bar_start(self, timestamp: datetime, equity: float, peak_equity: float) -> None:
        """Update daily loss anchor and check drawdown circuit breaker."""
        day = timestamp.date()
        if self._current_day != day:
            self._current_day = day
            self._day_start_equity = equity

        if peak_equity > 0.0:
            drawdown_pct = (peak_equity - equity) / peak_equity
            if drawdown_pct >= self.config.max_drawdown:
                self.halted = True
                self.halt_reason = (
                    f"Max drawdown limit breached ({drawdown_pct:.2%} >= {self.config.max_drawdown:.2%})."
                )

    def check_entry_order(
        self,
        *,
        symbol: str,
        quantity: float,
        entry_price: float,
        stop_loss: float | None,
        leverage: float,
        equity: float,
        peak_equity: float,
        open_positions: list[Position],
        mark_prices: dict[str, float],
        consecutive_losses: int,
        return_history: dict[str, pd.Series] | None = None,
    ) -> RiskDecision:
        """Evaluate whether a new entry order satisfies all configured risk limits."""
        if quantity <= 0.0 or entry_price <= 0.0:
            return RiskDecision(approved=False, reason="Non-positive order quantity or price.")

        if self.halted:
            return RiskDecision(approved=False, reason=self.halt_reason)

        # 1. Max total drawdown
        if peak_equity > 0.0:
            dd = (peak_equity - equity) / peak_equity
            if dd >= self.config.max_drawdown:
                self.halted = True
                self.halt_reason = (
                    f"Max total drawdown breached ({dd:.2%} >= {self.config.max_drawdown:.2%})."
                )
                return RiskDecision(approved=False, reason=self.halt_reason)

        # 2. Max daily loss
        if self._day_start_equity is not None and self._day_start_equity > 0.0:
            daily_loss = (self._day_start_equity - equity) / self._day_start_equity
            if daily_loss >= self.config.max_daily_loss:
                return RiskDecision(
                    approved=False,
                    reason=(
                        f"Max daily loss limit breached ({daily_loss:.2%} >= "
                        f"{self.config.max_daily_loss:.2%})."
                    ),
                )

        # 3. Max consecutive losses
        if consecutive_losses >= self.config.max_consecutive_losses:
            return RiskDecision(
                approved=False,
                reason=(
                    f"Max consecutive losses reached ({consecutive_losses} >= "
                    f"{self.config.max_consecutive_losses})."
                ),
            )

        # 4. Max leverage
        if leverage > self.config.max_leverage + 1e-9:
            return RiskDecision(
                approved=False,
                reason=f"Order leverage {leverage:.2f}x exceeds max_leverage {self.config.max_leverage:.2f}x.",
            )

        # 5. Max open positions
        if len(open_positions) >= self.config.max_open_positions:
            return RiskDecision(
                approved=False,
                reason=(
                    f"Max open positions reached ({len(open_positions)} >= "
                    f"{self.config.max_open_positions})."
                ),
            )

        # 6. Max risk per trade (if stop loss is defined, cap quantity if needed)
        adjusted_qty = quantity
        if stop_loss is not None and equity > 0.0:
            risk_per_unit = abs(entry_price - stop_loss)
            if risk_per_unit > 1e-12:
                max_allowed_risk = equity * self.config.max_risk_per_trade
                proposed_risk = risk_per_unit * adjusted_qty
                if proposed_risk > max_allowed_risk * 1.0001:
                    adjusted_qty = max_allowed_risk / risk_per_unit

        # 7. Max portfolio exposure
        current_exposure = sum(
            p.quantity * mark_prices.get(p.symbol, p.entry_price) for p in open_positions
        )
        max_exposure_quote = equity * self.config.max_portfolio_exposure
        remaining_exposure = max_exposure_quote - current_exposure
        if remaining_exposure <= 1e-6:
            return RiskDecision(
                approved=False,
                reason=(
                    f"Max portfolio exposure reached ({current_exposure / max(equity, 1e-9):.2f}x >= "
                    f"{self.config.max_portfolio_exposure:.2f}x)."
                ),
            )
        if adjusted_qty * entry_price > remaining_exposure:
            adjusted_qty = remaining_exposure / entry_price

        # 8. Max correlated exposure (when multi-symbol return history is available)
        if (
            return_history
            and symbol in return_history
            and open_positions
            and self.config.max_correlated_exposure < self.config.max_portfolio_exposure
        ):
            target_ret = return_history[symbol]
            correlated_exposure = 0.0
            for pos in open_positions:
                if pos.symbol == symbol:
                    correlated_exposure += pos.quantity * mark_prices.get(pos.symbol, pos.entry_price)
                elif pos.symbol in return_history:
                    aligned = pd.concat([target_ret, return_history[pos.symbol]], axis=1).dropna()
                    if len(aligned) >= 20:
                        corr = float(np.corrcoef(aligned.iloc[:, 0], aligned.iloc[:, 1])[0, 1])
                        if np.isfinite(corr) and abs(corr) >= self.config.correlation_threshold:
                            correlated_exposure += pos.quantity * mark_prices.get(
                                pos.symbol, pos.entry_price
                            )
            max_corr_quote = equity * self.config.max_correlated_exposure
            remaining_corr = max_corr_quote - correlated_exposure
            if remaining_corr <= 1e-6:
                return RiskDecision(
                    approved=False,
                    reason=(
                        f"Max correlated exposure reached for {symbol} "
                        f"({correlated_exposure / max(equity, 1e-9):.2f}x >= "
                        f"{self.config.max_correlated_exposure:.2f}x)."
                    ),
                )
            if adjusted_qty * entry_price > remaining_corr:
                adjusted_qty = remaining_corr / entry_price

        if adjusted_qty <= 1e-12:
            return RiskDecision(approved=False, reason="Position size reduced to zero by risk limits.")

        return RiskDecision(approved=True, adjusted_quantity=adjusted_qty)
