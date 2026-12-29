"""Performance benchmark for BacktestKripto core engine and vectorized indicators."""

from __future__ import annotations

import time

from backtestkripto.config.schema import AppConfig
from backtestkripto.data.synthetic import generate_synthetic_ohlcv
from backtestkripto.engine.backtester import BacktestEngine
from backtestkripto.indicators import adx, atr, bollinger_bands, ema, macd, rsi, vwap


def run_benchmark(n_bars: int = 10_000) -> None:
    df = generate_synthetic_ohlcv(n_bars=n_bars, timeframe="1h", seed=42)

    t0 = time.perf_counter()
    _ = ema(df["close"], 20)
    _ = rsi(df["close"], 14)
    _ = macd(df["close"])
    _ = bollinger_bands(df["close"])
    _ = atr(df["high"], df["low"], df["close"], 14)
    _ = adx(df["high"], df["low"], df["close"], 14)
    _ = vwap(df["high"], df["low"], df["close"], df["volume"], window=24)
    ind_elapsed = time.perf_counter() - t0

    cfg = AppConfig.model_validate(
        {
            "backtest": {
                "name": "Benchmark EMA 10k",
                "exchange": "binance",
                "market_type": "spot",
                "symbol": "BTC/USDT",
                "timeframe": "1h",
                "start_date": "2024-01-01",
                "end_date": "2026-01-01",
                "initial_capital": 10_000.0,
            },
            "execution": {"fee_rate": 0.001, "slippage_bps": 5.0},
            "risk": {"max_risk_per_trade": 0.01, "max_drawdown": 0.50, "max_open_positions": 3},
            "strategy": {
                "name": "ema_crossover",
                "parameters": {"fast_period": 20, "slow_period": 50, "stop_loss_atr": 2.0, "take_profit_atr": 3.0},
            },
        }
    )

    t1 = time.perf_counter()
    res = BacktestEngine(cfg).run({"BTC/USDT": df})
    eng_elapsed = time.perf_counter() - t1

    print(f"Bars processed:         {n_bars:,}")
    print(f"7 Indicators time:      {ind_elapsed:.3f}s ({n_bars / ind_elapsed:,.0f} bars/s)")
    print(f"Event-driven engine:    {eng_elapsed:.3f}s ({n_bars / eng_elapsed:,.0f} bars/s)")
    print(f"Total trades simulated: {res.metrics['total_trades']}")


if __name__ == "__main__":
    run_benchmark()
