# Execution Model & Simulation Assumptions

## Order Timing (Anti-Lookahead)

By default (`fill_on_next_open: true`, `allow_same_bar_close_fill: false`), signals emitted at the close of bar $t$ are converted into orders queued for execution starting on bar $t+1$. Market orders fill at bar $t+1$'s `open` plus adverse slippage, preventing impossible fills at bar $t$'s already-known `close`.

## Order Types

- **Market**: Executes at bar open plus adverse slippage (taker fee).
- **Limit**: Buy fills when `low <= limit_price`; sell fills when `high >= limit_price`. Passive resting fills pay maker fee with zero adverse slippage; immediately marketable fills are capped at `limit_price`.
- **Stop-Market**: Triggers when `high >= stop_price` (buy) or `low <= stop_price` (sell). **Gap-through-stop**: if the bar opens already past the stop price, execution reference is `candle.open` rather than the unavailable stop price.
- **Stop-Limit**: Triggers at `stop_price` and fills only if the candle range also satisfies `limit_price`.

## Fees & Slippage

- **Fees**: `commission = quantity * fill_price * rate` using `maker_fee` or `taker_fee`, or exchange presets (`binance_spot`, `binance_futures`, `bybit_spot`, `bybit_futures`, `okx_spot`, `okx_futures`).
- **Slippage Models**:
  - `fixed`: constant quote currency offset per unit.
  - `percentage`: `price * (1 +/- slippage_bps / 10_000)`.
  - `volume`: `base_bps + impact_coeff * (quantity / candle_volume)`.
  - `market_impact`: `base_bps + impact_coeff * sqrt(quantity / candle_volume)`.

## Liquidity & Partial Fills

Per-bar fill volume is capped at `candle.volume * max_volume_participation`. When `allow_partial_fills: true`, remaining quantity stays `PARTIALLY_FILLED` for subsequent bars (or cancels for `IOC`; rejects for `FOK`).

## Stop-Loss / Take-Profit Collision Policy

OHLCV candles do not record tick-level intrabar path ordering. When both SL and TP fall inside `[low, high]` on the same bar:
- `conservative` (default): assumes **stop-loss** triggers first.
- `optimistic`: assumes **take-profit** triggers first.
- `open_proximity`: assumes whichever level is closer to `candle.open` triggers first.

## Futures Margin, Funding & Liquidation

- **Initial Margin**: `notional / leverage`.
- **Maintenance Margin**: `notional * maintenance_margin_rate`.
- **Funding**: Applied at 8h intervals (or dataset `funding_rate` column). Positive rate: longs pay `-notional * rate`, shorts receive `+notional * rate`.
- **Liquidation**:
  - *Isolated*: Long liquidates if `low <= entry * (1 - 1/leverage + mmr)`; Short liquidates if `high >= entry * (1 + 1/leverage - mmr)`.
  - *Cross*: Portfolio liquidates if worst intrabar equity falls at or below total maintenance margin.

## Known Candle-Based Limitations

Candle backtests cannot model exact L2 orderbook queue priority, sub-bar tick path ordering, or exchange-specific tiered maintenance margin brackets without tick/orderbook data. Use `conservative` collision policy and stress-test slippage/fees via `backtestkripto.research.robustness`.
