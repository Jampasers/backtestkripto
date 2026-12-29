# Troubleshooting

## `No cached historical data found`
Run `backtest data download --exchange binance --symbol BTC/USDT --timeframe 1h --start 2024-01-01` first, pass `--download` to `backtest run`, or point `backtest.data_files` in your YAML config to a local CSV or Parquet file.

## Exchange API geo-blocking or rate limits
- Some exchanges restrict API access from specific cloud regions (e.g., Binance global API from US IPs). Switch `--exchange` to `bybit`, `okx`, `kraken`, or `coinbase`, or load local CSV/Parquet files.
- `CCXTProvider` automatically applies rate limiting and exponential backoff retries.

## `Spot market does not support leverage > 1.0`
Set `backtest.market_type: "perpetual"` (or `"futures"`) and `execution.margin_mode: "isolated"` (or `"cross"`) when testing leveraged or short-selling strategies.

## `Data validation failed`
Inspect the reported errors (`duplicate_timestamps`, `invalid_ohlc_rows`, `nan_rows`) using `backtest data validate --config <file>`. BacktestKripto intentionally refuses to silently fabricate missing candles.

## `backtest` command not found
Ensure your virtual environment is activated or that `$HOME/.local/bin` is on your `PATH`, or invoke via `python3 -m backtestkripto.cli.main`.
