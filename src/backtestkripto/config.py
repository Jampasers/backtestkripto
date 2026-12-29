"""Validated application configuration and YAML loading."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(slots=True)
class BacktestConfig:
    symbols: list[str] = field(default_factory=lambda: ["BTC/USDT"])
    timeframe: str = "1h"
    market_type: str = "spot"
    initial_capital: float = 10_000.0
    start: str | None = None
    end: str | None = None
    quote_currency: str = "USDT"
    seed: int = 42
    liquidate_at_end: bool = True


@dataclass(slots=True)
class ExecutionConfig:
    maker_fee: float = 0.001
    taker_fee: float = 0.001
    slippage_bps: float = 5.0
    max_volume_participation: float = 1.0
    collision_policy: str = "conservative"
    funding_rate_per_8h: float = 0.0
    maintenance_margin_rate: float = 0.005
    liquidation_fee_rate: float = 0.005


@dataclass(slots=True)
class RiskConfig:
    risk_per_trade: float = 0.01
    max_position_pct: float = 0.95
    max_leverage: float = 1.0
    max_open_positions: int = 5
    max_portfolio_exposure: float = 1.0
    max_drawdown: float = 0.30
    max_daily_loss: float = 0.10


@dataclass(slots=True)
class StrategyConfig:
    name: str = "ema_crossover"
    parameters: dict[str, Any] = field(default_factory=lambda: {"fast": 20, "slow": 50})


@dataclass(slots=True)
class AppConfig:
    backtest: BacktestConfig = field(default_factory=BacktestConfig)
    execution: ExecutionConfig = field(default_factory=ExecutionConfig)
    risk: RiskConfig = field(default_factory=RiskConfig)
    strategy: StrategyConfig = field(default_factory=StrategyConfig)

    def validate(self) -> None:
        b, e, r, s = self.backtest, self.execution, self.risk, self.strategy
        if not b.symbols or any(not x.strip() for x in b.symbols):
            raise ValueError("backtest.symbols must contain a non-empty symbol")
        if b.market_type not in {"spot", "perpetual"}:
            raise ValueError("backtest.market_type must be spot or perpetual")
        if b.initial_capital <= 0:
            raise ValueError("backtest.initial_capital must be positive")
        if e.maker_fee < 0 or e.taker_fee < 0 or e.slippage_bps < 0:
            raise ValueError("fees and slippage must be non-negative")
        if e.liquidation_fee_rate < 0 or not 0 <= e.maintenance_margin_rate < 0.5:
            raise ValueError("invalid maintenance margin or liquidation fee rate")
        if not 0 < e.max_volume_participation <= 1:
            raise ValueError("execution.max_volume_participation must be in (0, 1]")
        if e.collision_policy not in {"conservative", "optimistic"}:
            raise ValueError("collision_policy must be conservative or optimistic")
        if not 0 < r.risk_per_trade <= 1 or not 0 < r.max_position_pct <= 1:
            raise ValueError("risk percentages must be in (0, 1]")
        if r.max_leverage < 1 or r.max_open_positions < 1 or r.max_portfolio_exposure <= 0:
            raise ValueError("invalid leverage, position count, or portfolio exposure")
        if not 0 < r.max_drawdown <= 1 or not 0 < r.max_daily_loss <= 1:
            raise ValueError("loss limits must be in (0, 1]")
        if s.name not in {"ema_crossover", "rsi_mean_reversion", "macd", "bollinger", "donchian"}:
            raise ValueError(f"Unknown strategy: {s.name}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "AppConfig":
        config = cls(
            backtest=BacktestConfig(**raw.get("backtest", {})),
            execution=ExecutionConfig(**raw.get("execution", {})),
            risk=RiskConfig(**raw.get("risk", {})),
            strategy=StrategyConfig(**raw.get("strategy", {})),
        )
        config.validate()
        return config


def load_config(path: str | Path) -> AppConfig:
    config_path = Path(path)
    if not config_path.is_file():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError("Configuration root must be a YAML mapping")
    return AppConfig.from_dict(raw)
