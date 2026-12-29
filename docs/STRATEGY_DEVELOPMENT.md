# Strategy Development Guide

Strategies subclass `backtestkripto.strategies.Strategy` and register themselves with `@StrategyRegistry.register`.

## Interface Contract

1. **`initialize(symbols, timeframe)`**: Optional one-time setup.
2. **`compute_indicators(symbol, df)`**: Vectorized, strictly causal indicator calculation. Never use negative shifts (`shift(-k)`) or full-series centering/normalization.
3. **`on_bar(context)`**: Receives a read-only `StrategyContext` whose `history()`, `indicators()`, and `higher_timeframe()` views are truncated to `context.current_time`. Returns a list of `SignalEvent` objects.
4. **`manage_positions(context)`**: Optional hook for custom exits or partial profit-taking (`size_fraction < 1.0`).

## Minimal Custom Strategy Example

```python
import pandas as pd
from backtestkripto.core.enums import SignalDirection
from backtestkripto.core.events import SignalEvent
from backtestkripto.indicators import ema, atr
from backtestkripto.strategies import Strategy, StrategyContext, StrategyRegistry

@StrategyRegistry.register
class CustomTrendStrategy(Strategy):
    name = "custom_trend"
    version = "1.0.0"
    description = "EMA trend filter with ATR stop-loss."

    def compute_indicators(self, symbol: str, df: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "ema_fast": ema(df["close"], int(self.parameters.get("fast", 12))),
                "ema_slow": ema(df["close"], int(self.parameters.get("slow", 26))),
                "atr": atr(df["high"], df["low"], df["close"], 14),
            },
            index=df.index,
        )

    def on_bar(self, context: StrategyContext) -> list[SignalEvent]:
        signals: list[SignalEvent] = []
        for sym, candle in context.current_candles.items():
            ind = context.indicators(sym)
            if len(ind) < 2:
                continue
            fast, slow = float(ind["ema_fast"].iloc[-1]), float(ind["ema_slow"].iloc[-1])
            atr_val = float(ind["atr"].iloc[-1])
            if pd.isna(fast) or pd.isna(slow) or pd.isna(atr_val):
                continue
            if fast > slow and not context.has_position(sym):
                signals.append(
                    SignalEvent(
                        timestamp=context.current_time,
                        symbol=sym,
                        direction=SignalDirection.LONG,
                        stop_loss=candle.close - 2.0 * atr_val,
                        take_profit=candle.close + 3.0 * atr_val,
                    )
                )
            elif fast < slow and context.has_position(sym):
                signals.append(
                    SignalEvent(
                        timestamp=context.current_time,
                        symbol=sym,
                        direction=SignalDirection.EXIT_LONG,
                    )
                )
        return signals
```

## Verifying Zero Look-Ahead Bias

Run the built-in prefix-invariance detector on any new strategy:

```python
from backtestkripto.research import detect_lookahead_bias

audit = detect_lookahead_bias(config=cfg, market_data=market_data)
assert not audit["lookahead_detected"]
```
