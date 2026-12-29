# Architecture

BacktestKripto is organized as a modular Python package under `src/backtestkripto/` with strict domain boundaries so each subsystem can be tested, swapped, or extended independently.

## Subsystem Map

| Module | Responsibility |
| --- | --- |
| `core/` | Domain enums (`MarketType`, `OrderType`, `MarginMode`, `CollisionPolicy`), immutable/mutable models (`Candle`, `Order`, `Fill`, `Position`, `Trade`, `EquitySnapshot`), events, and exception hierarchy. |
| `config/` | Pydantic v2 schemas (`AppConfig`) and YAML/JSON loader with cross-field validation (e.g., spot leverage checks, date ordering). |
| `data/` | UTC normalizer, integrity validator (`validate_ohlcv`), Parquet incremental cache & SHA-256 dataset fingerprinting, CCXT/CSV/Parquet providers, and deterministic test data generator. |
| `indicators/` | 20 causal, vectorized indicators grouped into `trend`, `momentum`, `volatility`, and `volume`. |
| `execution/` | `FeeModel`, 4 `SlippageModel` implementations, `MarginModel` (initial/maintenance margin, funding, isolated/cross liquidation), and `ExecutionSimulator`. |
| `portfolio/` | `PortfolioManager` implementing unified cash/margin accounting, multi-symbol simultaneous positions, partial closes, realized/unrealized PnL, and equity snapshots. |
| `risk/` | 6 position sizing algorithms (`sizing.py`) and `RiskManager` (`controls.py`) enforcing live trade/portfolio limits inside the engine loop. |
| `strategies/` | `Strategy` ABC, strictly causal `StrategyContext`, `StrategyRegistry`, and 8 built-in strategies. |
| `engine/` | `BacktestEngine` orchestrating synchronized multi-symbol/MTF bar-by-bar execution. |
| `analytics/` | Performance, risk, trade, and portfolio metrics plus Buy-and-Hold benchmark comparison. |
| `research/` | Grid/Random/Bayesian optimization, rolling & anchored walk-forward analysis, Monte Carlo/bootstrap/sensitivity suites, and look-ahead/overfitting validators. |
| `persistence/` | `ResultStore` protocol and `SQLiteStore` backend (normalized schema designed for straightforward PostgreSQL migration). |
| `reporting/` | Interactive Plotly figures (`charts.py`) and HTML/JSON/CSV/Parquet exporters (`exporter.py`). |
| `cli/` | Typer + Rich CLI (`backtest`) exposing all operational workflows. |

## Bar-by-Bar Event Loop (Zero Look-Ahead)

For each synchronized timestamp `t` across the symbol universe:
1. **Execute Pending Orders**: Orders queued from prior bars (`<= t-1`) are evaluated against bar `t` (`open`, `high`, `low`, `volume`).
2. **Liquidation Check**: For futures/perpetuals, check isolated and cross-margin liquidation thresholds against candle extremes.
3. **Stop-Loss / Take-Profit Evaluation**: Evaluate intrabar SL/TP triggers using the configured collision policy, then update trailing stops and break-even stops (taking effect on `t+1`).
4. **Funding Settlement**: Apply realized funding cash flows on funding timestamps.
5. **Mark-to-Market Snapshot & Risk Update**: Record `EquitySnapshot` and update daily loss / drawdown circuit breakers.
6. **Strategy Evaluation**: Build a truncated `StrategyContext` (`history[:idx+1]`, `indicators[:idx+1]`, completed higher-timeframe bars where `close_timestamp <= t`) and collect `SignalEvent`s.
7. **Sizing, Risk Gate & Order Queuing**: Size new entries, validate against `RiskManager`, and queue approved orders for bar `t+1`.
