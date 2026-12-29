"""Fee models and exchange-specific fee schedules."""

from __future__ import annotations

from dataclasses import dataclass

from backtestkripto.config.schema import ExecutionSectionConfig

EXCHANGE_FEE_PRESETS: dict[str, tuple[float, float]] = {
    # (maker_fee, taker_fee) — standard retail VIP-0 tiers
    "binance_spot": (0.0010, 0.0010),
    "binance_futures": (0.0002, 0.0005),
    "bybit_spot": (0.0010, 0.0010),
    "bybit_futures": (0.0002, 0.00055),
    "okx_spot": (0.0008, 0.0010),
    "okx_futures": (0.0002, 0.0005),
}


@dataclass(frozen=True, slots=True)
class FeeModel:
    """Calculates maker/taker commissions per order fill."""

    maker_fee: float = 0.001
    taker_fee: float = 0.001

    @classmethod
    def from_config(cls, config: ExecutionSectionConfig) -> FeeModel:
        if config.fee_preset and config.fee_preset.lower() in EXCHANGE_FEE_PRESETS:
            maker, taker = EXCHANGE_FEE_PRESETS[config.fee_preset.lower()]
            return cls(maker_fee=maker, taker_fee=taker)
        maker = config.maker_fee if config.maker_fee is not None else config.fee_rate
        taker = config.taker_fee if config.taker_fee is not None else config.fee_rate
        return cls(maker_fee=maker, taker_fee=taker)

    def calculate(self, notional: float, *, is_maker: bool) -> float:
        """Compute commission in quote currency for a given fill notional."""
        rate = self.maker_fee if is_maker else self.taker_fee
        return abs(notional) * rate
