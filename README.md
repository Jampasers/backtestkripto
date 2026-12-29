# BacktestKripto

Production-grade, event-driven cryptocurrency quantitative backtesting and strategy research platform.

## Key Capabilities

- **Event-Driven Engine with Anti-Lookahead Guarantees**: Strict bar-by-bar simulation clock (`signal on bar t close -> order queued for bar t+1 open`), multi-symbol synchronization, and completed-bar multi-timeframe resampling.
- **Realistic Execution Simulation**: Maker/taker fees with exchange presets (Binance, Bybit, OKX), 4 slippage models (`fixed`, `percentage`, `volume`, `market_impact`), volume participation caps & partial fills, gap-through-stop handling, SL/TP collision policies (`conservative`, `optimistic`, `open_proximity`), and futures margin, funding payments, and isolated/cross liquidation.
- **Historical Data Infrastructure**: CCXT historical downloader (pagination, rate limiting, exponential backoff retries, funding rates), local CSV/Parquet loaders, incremental Parquet caching, UTC normalization, SHA-256 dataset fingerprinting, and strict integrity auditing (never fabricates missing bars).
- **20 Vectorized Technical Indicators & 8 Built-in Strategies**: Trend, momentum, volatility, and volume indicators with unit tests; SMA/EMA Crossover, RSI Mean Reversion, MACD, Bollinger Bands, Donchian Breakout, ATR Trend Following, and VWAP strategies.
- **Active Risk Management**: 6 position sizing algorithms (`fixed_quantity`, `fixed_equity_pct`, `fixed_fractional`, `risk_based`, `atr_based`, `volatility_adjusted`) and live engine enforcement of max risk/trade, max daily loss, max drawdown, max open positions, max portfolio exposure, max leverage, max consecutive losses, and correlated exposure.
- **Advanced Strategy Research**: Grid, Random, and Bayesian (GP-EI) optimization with constraints and multiprocessing; rolling & anchored Walk-Forward Analysis with zero out-of-sample leakage; Monte Carlo trade reshuffling, bootstrap confidence intervals, slippage/fee/parameter sensitivity, look-ahead prefix-invariance audit, and overfitting/multiple-testing diagnostics.
- **Persistence & Interactive Reporting**: SQLite result store (PostgreSQL-ready schema) plus interactive HTML (Plotly), JSON, CSV, and Parquet exports.

## Quickstart

```bash
git clone https://github.com/Jampasers/backtestkripto.git
cd backtestkripto
python3 -m pip install -e ".[dev]"

# List built-in strategies
backtest strategies

# Download historical data from Binance (or Bybit / OKX)
backtest data download --exchange binance --symbol BTC/USDT --timeframe 1h --start 2024-01-01 --end 2025-01-01

# Validate dataset integrity
backtest data validate --config configs/btc_ema.yaml

# Run a backtest and export interactive reports
backtest run --config configs/btc_ema.yaml --report-dir reports

# Run parameter optimization and walk-forward validation
backtest optimize --config configs/btc_ema.yaml
backtest walk-forward --config configs/btc_ema.yaml

# Generate reports or compare persisted runs
backtest runs
backtest report --run-id <RUN_ID> --output-dir reports
backtest compare --runs <RUN_ID_1> --runs <RUN_ID_2> --output-html reports/compare.html
```

## Documentation

- [Installation](docs/INSTALLATION.md)
- [Architecture](docs/ARCHITECTURE.md)
- [Configuration Reference](docs/CONFIGURATION.md)
- [Data Sources & Integrity](docs/DATA_SOURCES.md)
- [Execution Model & Assumptions](docs/EXECUTION_MODEL.md)
- [Strategy Development Guide](docs/STRATEGY_DEVELOPMENT.md)
- [Performance Metrics & Formulas](docs/METRICS.md)
- [Testing & Quality Assurance](docs/TESTING.md)
- [Troubleshooting](docs/TROUBLESHOOTING.md)
- [Contributing](docs/CONTRIBUTING.md)


## Telegram Report Notifications

Export your Telegram Bot credentials as environment variables (never commit tokens to YAML or Git):

```bash
export TELEGRAM_BOT_TOKEN="123456:ABC-your-bot-token"
export TELEGRAM_CHAT_ID="your_chat_or_group_id"

# Verify connectivity
backtest notify telegram-test

# Run a backtest and automatically send the summary + interactive HTML report
backtest run --config configs/btc_ema.yaml --report-dir reports --notify-telegram

# Or send any previously persisted run to Telegram
backtest report --run-id <RUN_ID> --notify-telegram
```

## Safety Notice

BacktestKripto is strictly a historical research and simulation platform. It does not place live orders or execute real-money trades. Optional read-only exchange API keys are read exclusively from environment variables (`BINANCE_API_KEY`, `BINANCE_API_SECRET`, etc.).
