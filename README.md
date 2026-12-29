# BacktestKripto

An event-driven cryptocurrency backtesting and quantitative research toolkit. Built for reproducible historical simulation and CPU-parallel strategy research—not live trading.

## Capabilities

- Causal timing: signals are calculated from a completed candle and market orders fill at the next available candle open.
- Spot and linear perpetual simulation: long/short perpetuals, configurable fees, adverse slippage, candle-volume participation caps, stops, targets, fixed-rate funding assumptions, and approximate maintenance-margin liquidation.
- Data pipeline: CSV/Parquet import/export, UTC normalization, OHLC integrity checks, gap reporting, deterministic synthetic data for smoke tests, and paginated CCXT historical downloads with retry/backoff.
- Five built-in strategies: EMA crossover, RSI mean reversion, MACD, Bollinger re-entry, and Donchian breakout.
- Risk controls: risk-based sizing, per-position and portfolio exposure caps, max open positions, daily loss halt, and peak drawdown halt.
- Research: bounded grid/random parameter search with multiprocessing, strict train-only parameter selection, out-of-sample baseline comparison, and chronological walk-forward folds.
- Analytics: net PnL, CAGR, Sharpe, Sortino, volatility, max drawdown, Calmar, profit factor, win rate, expectancy, trade extremes, buy-and-hold comparison, fees, funding, estimated slippage, and dataset fingerprints.
- Results: JSON summary, CSV trades/orders/equity, and interactive HTML equity/drawdown report.

> **Research warning:** OHLCV backtests cannot reconstruct intrabar price paths, order-book depth, queue priority, latency, or all exchange-specific rules. Perpetual funding uses a configured constant rate, and liquidation is an approximation. Validate assumptions against exchange specifications and independent data. Synthetic data is only for installation smoke tests. No live orders are sent.

## Requirements

- Python 3.11+
- Windows, Linux, or macOS
- Internet access for exchange downloads
- Optional pyarrow for Parquet support

## Install

### Windows PowerShell

~~~powershell
git clone https://github.com/Jampasers/backtestkripto.git
cd backtestkripto
.\scripts\setup_windows.ps1 -InstallParquet
.\scripts\run_smoke.ps1
~~~

Manual setup:

~~~powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev,parquet]"
backtest --help
~~~

### Linux

~~~bash
git clone https://github.com/Jampasers/backtestkripto.git
cd backtestkripto
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev,parquet]"
~~~

## First run (no API keys)

Generate deterministic sample candles and run a complete smoke backtest:

~~~bash
backtest data synthetic --bars 3000 --output data/BTCUSDT_1h.csv
backtest run --config configs/smoke.yaml --data data/BTCUSDT_1h.csv --output reports/smoke
~~~

Synthetic candles prove that installation, execution, and reporting work. They do **not** indicate a profitable strategy.

## Download real historical market data

Public OHLCV downloads do not normally require exchange credentials:

~~~bash
backtest data download \
  --exchange binance \
  --symbol BTC/USDT \
  --timeframe 1h \
  --market-type spot \
  --start 2023-01-01 \
  --end 2025-01-01 \
  --output data/BTCUSDT_1h.parquet

backtest data validate data/BTCUSDT_1h.parquet --timeframe 1h
backtest run --config configs/spot_ema.yaml --data data/BTCUSDT_1h.parquet --output reports/btc-ema
~~~

The downloader paginates, applies rate limits and retry backoff, and does not fabricate missing bars. Some exchanges restrict API access based on the server's public IP or jurisdiction. If Binance returns HTTP 451, this means Binance rejected that server IP under its eligibility rules; it is not an API-key or application bug. The downloader stops immediately instead of retrying the permanent rejection. Select another market-data provider whose public API is available and permitted for the server location, for example `--exchange okx` or `--exchange bybit` after checking provider availability. For multiple symbols, provide one file per symbol in --data-dir, named like BTCUSDT_1h.parquet. Never commit API secrets or put them in YAML.

## Parameter optimization

~~~bash
backtest optimize \
  --config configs/spot_ema.yaml \
  --data data/BTCUSDT_1h.parquet \
  --param fast=8,12,16,20 \
  --param slow=30,40,50,60 \
  --metric sharpe_ratio \
  --method grid \
  --workers 8 \
  --output reports/optimization.json
~~~

Methods: grid evaluates every combination; random samples up to --trials. A candidate ceiling prevents accidental combinatorial explosions. Only explicitly searched keys are overridden; other strategy parameters remain unchanged from the config. Optimize only on training data, then evaluate on untouched data.

For a 16-vCPU virtual machine, start at 8 workers and benchmark 8/12/16 using the same dataset:

~~~bash
python benchmarks/benchmark_workers.py --config configs/spot_ema.yaml --data data/BTCUSDT_1h.parquet --workers 1,4,8,12,16 --trials 24
~~~

More workers are not automatically faster. KubeVirt host contention, RAM pressure, and storage I/O can change the best setting.

## Strict out-of-sample evaluation

The `out-of-sample` command selects parameters using only the training dataset, freezes the best candidate, and then evaluates both the unchanged baseline and selected candidate on a later test dataset. It rejects overlapping train/test timestamps. The test file is not passed to the optimizer. The CLI currently accepts one symbol; the Python research API supports configured multi-symbol portfolios.

Download a separate 2025 test file (end is exclusive):

~~~powershell
backtest data download --exchange okx --symbol BTC/USDT --timeframe 1h --market-type spot --start 2025-01-01 --end 2026-01-01 --output data/BTCUSDT_1h_2025.parquet
backtest data validate data/BTCUSDT_1h_2025.parquet --timeframe 1h
~~~

Then optimize only on the 2024 training file (the configured date range in `configs/spot_ema.yaml`) and compare on 2025:

~~~powershell
backtest out-of-sample `
  --config configs/spot_ema.yaml `
  --train-data data/BTCUSDT_1h.parquet `
  --test-data data/BTCUSDT_1h_2025.parquet `
  --param fast=8,12,16,20,25,30 `
  --param slow=35,40,50,60,70,80 `
  --metric sharpe_ratio `
  --method grid `
  --workers 8 `
  --output reports/oos-2025/comparison.json
~~~

The command writes the comparison JSON, independent baseline and optimized reports, and an equity comparison HTML file. The selected parameters and all selection scores come from training data only. A positive OOS result still does not prove future profitability.

## Walk-forward validation

~~~bash
backtest walk-forward \
  --config configs/spot_ema.yaml \
  --data data/BTCUSDT_1h.parquet \
  --train-bars 2000 \
  --test-bars 500 \
  --param fast=8,12,16 \
  --param slow=30,40,50 \
  --workers 8 \
  --output reports/walk-forward.json
~~~

Each fold searches only its earlier training slice, then evaluates the selected parameters on the subsequent unseen test slice. Indicators warm up from the supplied slice, so account for first-window warm-up effects and use sufficiently long test windows. Walk-forward testing cannot guarantee future performance.

## Strategies

| Name | Common parameters | Signal |
|---|---|---|
| ema_crossover | fast=20, slow=50, stop_atr=2.5, take_profit_atr=4 | EMA cross |
| rsi_mean_reversion | period=14, oversold=30, overbought=70 | RSI exits an extreme |
| macd | fast=12, slow=26, signal=9 | MACD/signal cross |
| bollinger | period=20, deviations=2 | Re-entry from an outer band |
| donchian | entry_period=20, exit_period=10 | Previous-channel breakout |

List them with backtest strategies. Custom strategies can return a causal SignalFrame; see examples/custom_strategy.py.

## Configuration notes

- backtest.market_type: spot or perpetual.
- execution.maker_fee / taker_fee: decimal fee rates. Market fills currently use taker fees.
- execution.slippage_bps: adverse slippage in basis points; 5 = 0.05%.
- execution.max_volume_participation: maximum simulated quantity as a fraction of candle volume.
- execution.collision_policy: conservative selects stop loss if stop and target are both touched in one candle.
- execution.funding_rate_per_8h: assumed funding rate applied at UTC 8-hour boundaries. Positive rates charge longs and credit shorts.
- risk.risk_per_trade: fraction of equity risked based on reference entry-to-stop distance.
- risk.max_position_pct, max_leverage, max_portfolio_exposure: notional/exposure caps.
- risk.max_daily_loss, max_drawdown: halt new entries after configured limits; existing positions remain managed.

## Data format

CSV/Parquet files need these columns:

~~~text
timestamp,open,high,low,close,volume
2024-01-01T00:00:00Z,42000,42100,41900,42050,123.45
~~~

Timestamps are normalized to UTC. Rows are sorted and duplicate timestamps are deduplicated (last row wins). Invalid prices, missing/non-finite fields, negative volume, and invalid candle geometry are rejected. Gap reporting is informational; missing bars are never synthesized.

## Important execution assumptions

- Market orders fill at next available bar open plus/minus configured slippage. The volume participation cap uses the previous completed candle's volume as a causal liquidity proxy; current-candle volume is not known at the open.
- Stops/targets are evaluated using OHLC ranges; the actual intrabar path is unknown.
- Simulated market fills use taker fees; maker fees are reserved for future limit-order support.
- Volume caps do not model order-book depth or multi-level partial fills.
- In spot mode, bearish/short signals close an existing long position or are recorded as ignored signals when flat; they never create short-entry orders.
- Perpetual mode models linear-contract PnL and a simplified funding/margin model. It does not ingest historical funding series, exchange maintenance-margin tiers, insurance funds, partial liquidation, inverse contracts, or exchange-specific filters.
- Cross-margin collateral sharing and exchange liquidation mechanics are simplified.
- Walk-forward optimizer does not see OOS data; indicators are warmed up within each provided data slice.
- No live execution, wallet management, private API key storage, or real-money trading is included.

## Development

~~~bash
python -m pip install -e ".[dev,parquet]"
ruff check src tests
pytest --cov=backtestkripto --cov-report=term-missing
~~~

## License

MIT. See LICENSE.
