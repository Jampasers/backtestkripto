"""Validated Pydantic configuration schemas for BacktestKripto."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from backtestkripto.core.enums import CollisionPolicy, MarginMode, MarketType, StrategyMode
from backtestkripto.utils.timeframes import timeframe_to_seconds


class BacktestSectionConfig(BaseModel):
    """Core backtest identity, market, universe, and capital settings."""

    name: str = Field(..., min_length=1)
    exchange: str = Field(default="binance", min_length=1)
    market_type: MarketType = Field(default=MarketType.SPOT)
    symbol: str | None = Field(default=None)
    symbols: list[str] = Field(default_factory=list)
    timeframe: str = Field(default="1h")
    higher_timeframes: list[str] = Field(default_factory=list)
    start_date: str = Field(..., description="ISO date or datetime string (UTC)")
    end_date: str = Field(..., description="ISO date or datetime string (UTC)")
    initial_capital: float = Field(default=10_000.0, gt=0.0)
    quote_currency: str = Field(default="USDT", min_length=1)
    data_dir: str = Field(default="data/cache")
    data_files: dict[str, str] = Field(
        default_factory=dict,
        description="Optional mapping of symbol -> local CSV/Parquet file path",
    )
    benchmark_symbol: str | None = Field(default=None)
    risk_free_rate: float = Field(default=0.0, ge=-0.2, le=0.5)
    seed: int = Field(default=42)
    db_path: str = Field(default="backtest_results.db")
    strict_data_validation: bool = Field(default=False)

    @field_validator("timeframe")
    @classmethod
    def _validate_timeframe(cls, v: str) -> str:
        timeframe_to_seconds(v)
        return v

    @field_validator("higher_timeframes")
    @classmethod
    def _validate_higher_timeframes(cls, v: list[str]) -> list[str]:
        for tf in v:
            timeframe_to_seconds(tf)
        return v

    @model_validator(mode="after")
    def _normalize_symbols_and_dates(self) -> BacktestSectionConfig:
        if not self.symbols:
            if not self.symbol:
                raise ValueError("Either 'symbol' or 'symbols' must be specified.")
            self.symbols = [self.symbol]
        elif self.symbol and self.symbol not in self.symbols:
            self.symbols = [self.symbol, *self.symbols]
        if self.symbol is None:
            self.symbol = self.symbols[0]

        start_dt = datetime.fromisoformat(self.start_date.replace("Z", "+00:00"))
        end_dt = datetime.fromisoformat(self.end_date.replace("Z", "+00:00"))
        if end_dt <= start_dt:
            raise ValueError(
                f"end_date ({self.end_date}) must be strictly after start_date ({self.start_date})."
            )
        return self


class ExecutionSectionConfig(BaseModel):
    """Execution simulation, fees, slippage, liquidity, and futures margin settings."""

    fee_rate: float = Field(default=0.001, ge=0.0, le=0.1)
    maker_fee: float | None = Field(default=None, ge=0.0, le=0.1)
    taker_fee: float | None = Field(default=None, ge=0.0, le=0.1)
    fee_preset: str | None = Field(default=None)

    slippage_model: Literal["fixed", "percentage", "volume", "market_impact"] = Field(
        default="percentage"
    )
    slippage_bps: float = Field(default=5.0, ge=0.0, le=1000.0)
    fixed_slippage: float = Field(default=0.0, ge=0.0)
    volume_impact_coeff: float = Field(default=0.1, ge=0.0)

    max_volume_participation: float = Field(
        default=0.10,
        gt=0.0,
        le=1.0,
        description="Maximum fraction of candle volume an order can fill per bar",
    )
    allow_partial_fills: bool = Field(default=True)
    collision_policy: CollisionPolicy = Field(default=CollisionPolicy.CONSERVATIVE)
    fill_on_next_open: bool = Field(
        default=True,
        description="Prevent look-ahead bias by executing bar-close signals on next bar open",
    )
    allow_same_bar_close_fill: bool = Field(
        default=False,
        description="Explicit opt-in for same-bar close fill (disabled by default to prevent look-ahead bias)",
    )

    margin_mode: MarginMode = Field(default=MarginMode.CASH)
    leverage: float = Field(default=1.0, ge=1.0, le=125.0)
    maintenance_margin_rate: float = Field(default=0.005, gt=0.0, lt=0.5)
    default_funding_rate: float = Field(default=0.0, ge=-0.05, le=0.05)
    funding_interval_hours: int = Field(default=8, ge=1, le=24)

    @model_validator(mode="after")
    def _resolve_fees(self) -> ExecutionSectionConfig:
        if self.maker_fee is None:
            self.maker_fee = self.fee_rate
        if self.taker_fee is None:
            self.taker_fee = self.fee_rate
        return self


class RiskSectionConfig(BaseModel):
    """Active risk controls and position sizing configuration."""

    sizing_method: Literal[
        "fixed_quantity",
        "fixed_equity_pct",
        "fixed_fractional",
        "risk_based",
        "atr_based",
        "volatility_adjusted",
    ] = Field(default="risk_based")
    fixed_quantity: float = Field(default=0.1, gt=0.0)
    equity_pct: float = Field(default=0.10, gt=0.0, le=10.0)
    max_risk_per_trade: float = Field(default=0.01, gt=0.0, le=0.5)
    max_daily_loss: float = Field(default=0.05, gt=0.0, le=1.0)
    max_drawdown: float = Field(default=0.20, gt=0.0, le=1.0)
    max_open_positions: int = Field(default=3, ge=1, le=100)
    max_portfolio_exposure: float = Field(default=1.0, gt=0.0, le=125.0)
    max_leverage: float = Field(default=1.0, ge=1.0, le=125.0)
    max_consecutive_losses: int = Field(default=10, ge=1, le=1000)
    max_correlated_exposure: float = Field(default=1.0, gt=0.0, le=125.0)
    correlation_threshold: float = Field(default=0.80, ge=0.0, le=1.0)
    target_volatility: float = Field(default=0.15, gt=0.0, le=5.0)


class StrategySectionConfig(BaseModel):
    """Strategy identifier, directional mode, and typed parameter dict."""

    name: str = Field(..., min_length=1)
    mode: StrategyMode = Field(default=StrategyMode.LONG_ONLY)
    parameters: dict[str, Any] = Field(default_factory=dict)


class OptimizationSectionConfig(BaseModel):
    """Parameter optimization settings."""

    method: Literal["grid", "random", "bayesian"] = Field(default="grid")
    metric: str = Field(default="sharpe_ratio")
    n_trials: int = Field(default=25, ge=1, le=10000)
    max_workers: int = Field(default=1, ge=1, le=32)
    param_space: dict[str, list[Any]] = Field(default_factory=dict)
    constraints: list[str] = Field(
        default_factory=list,
        description="Safe inequality expressions like 'fast_period < slow_period'",
    )


class WalkForwardSectionConfig(BaseModel):
    """Walk-forward validation settings."""

    mode: Literal["rolling", "anchored"] = Field(default="rolling")
    in_sample_bars: int = Field(default=500, ge=50)
    out_of_sample_bars: int = Field(default=200, ge=20)
    step_bars: int | None = Field(default=None, ge=10)
    metric: str = Field(default="sharpe_ratio")




class TelegramNotificationConfig(BaseModel):
    """Telegram Bot API notification settings (credentials via environment variables)."""

    enabled: bool = Field(default=False)
    bot_token_env: str = Field(default="TELEGRAM_BOT_TOKEN", min_length=1)
    chat_id: str | None = Field(default=None)
    chat_id_env: str = Field(default="TELEGRAM_CHAT_ID", min_length=1)
    send_summary: bool = Field(default=True)
    send_html_report: bool = Field(default=True)
    send_json_report: bool = Field(default=False)
    timeout_seconds: float = Field(default=15.0, gt=0.0, le=120.0)
    max_retries: int = Field(default=3, ge=1, le=10)


class NotificationsSectionConfig(BaseModel):
    """Outbound notification channels for backtest reports."""

    telegram: TelegramNotificationConfig = Field(default_factory=TelegramNotificationConfig)


class AppConfig(BaseModel):
    """Top-level configuration object for a BacktestKripto run."""

    backtest: BacktestSectionConfig
    execution: ExecutionSectionConfig = Field(default_factory=ExecutionSectionConfig)
    risk: RiskSectionConfig = Field(default_factory=RiskSectionConfig)
    strategy: StrategySectionConfig
    optimization: OptimizationSectionConfig = Field(default_factory=OptimizationSectionConfig)
    walk_forward: WalkForwardSectionConfig = Field(default_factory=WalkForwardSectionConfig)
    notifications: NotificationsSectionConfig = Field(default_factory=NotificationsSectionConfig)

    @model_validator(mode="after")
    def _cross_validate(self) -> AppConfig:
        if self.backtest.market_type == MarketType.SPOT:
            if self.execution.leverage > 1.0:
                raise ValueError("Spot market does not support leverage > 1.0.")
            if self.execution.margin_mode != MarginMode.CASH:
                raise ValueError("Spot market requires margin_mode='cash'.")
        if self.execution.leverage > self.risk.max_leverage:
            raise ValueError(
                f"execution.leverage ({self.execution.leverage}) exceeds "
                f"risk.max_leverage ({self.risk.max_leverage})."
            )
        return self
