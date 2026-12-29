"""Position sizing algorithms for quantitative risk management."""

from __future__ import annotations

from backtestkripto.config.schema import RiskSectionConfig


def compute_position_size(
    *,
    config: RiskSectionConfig,
    equity: float,
    available_cash: float,
    entry_price: float,
    stop_loss: float | None = None,
    atr_value: float | None = None,
    realized_volatility: float | None = None,
    leverage: float = 1.0,
    fee_rate: float = 0.001,
    quantity_override: float | None = None,
) -> float:
    """Compute base-asset order quantity according to configured position sizing method."""
    if entry_price <= 0.0 or equity <= 0.0 or available_cash <= 0.0:
        return 0.0

    if quantity_override is not None:
        raw_qty = max(0.0, quantity_override)
    else:
        method = config.sizing_method
        if method == "fixed_quantity":
            raw_qty = config.fixed_quantity
        elif method == "fixed_equity_pct":
            notional = equity * config.equity_pct
            raw_qty = notional / entry_price
        elif method in {"fixed_fractional", "risk_based"}:
            risk_budget = equity * config.max_risk_per_trade
            if stop_loss is not None and abs(entry_price - stop_loss) > 1e-12:
                risk_per_unit = abs(entry_price - stop_loss)
                raw_qty = risk_budget / risk_per_unit
            else:
                raw_qty = (equity * config.equity_pct) / entry_price
        elif method == "atr_based":
            risk_budget = equity * config.max_risk_per_trade
            if atr_value is not None and atr_value > 1e-12:
                raw_qty = risk_budget / atr_value
            else:
                raw_qty = (equity * config.equity_pct) / entry_price
        elif method == "volatility_adjusted":
            if realized_volatility is not None and realized_volatility > 1e-6:
                weight = min(config.max_portfolio_exposure, config.target_volatility / realized_volatility)
                raw_qty = (equity * weight) / entry_price
            else:
                raw_qty = (equity * config.equity_pct) / entry_price
        else:
            raw_qty = (equity * config.equity_pct) / entry_price

    # Cap by max_portfolio_exposure and available cash/margin (leaving room for commission)
    max_notional_exposure = equity * config.max_portfolio_exposure
    max_notional_cash = (available_cash * max(1.0, leverage)) / (1.0 + fee_rate * max(1.0, leverage) + 1e-6)
    max_qty = min(max_notional_exposure, max_notional_cash) / entry_price

    return max(0.0, min(raw_qty, max_qty))
