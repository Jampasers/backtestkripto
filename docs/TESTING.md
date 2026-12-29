# Testing & Quality Assurance

## Running Tests, Linting, and Type Checks

```bash
# Full automated test suite
pytest -v

# Linting (Ruff)
ruff check src tests benchmarks

# Static type checking (Mypy)
mypy src/backtestkripto

# Performance benchmark (10,000 bars)
python3 benchmarks/benchmark_engine.py
```

## Test Coverage Breakdown

| Test Module | Coverage |
| --- | --- |
| `tests/test_indicators.py` | Reference-value checks, bounds, warm-up NaNs, and determinism for all 20 indicators. |
| `tests/test_data_validation.py` | Duplicate, gap, NaN, and invalid OHLCV detection; CSV/Parquet loaders; incremental cache & format-invariant SHA-256 fingerprints. |
| `tests/test_execution_and_accounting.py` | Maker/taker fees, 4 slippage models, partial fills, gap-through-stop, SL/TP collision policies, expiration, partial closes, and exact equity identity `final_equity == initial_capital + sum(trade.net_pnl)`. |
| `tests/test_futures_margin_liquidation.py` | Leveraged futures, realized funding (long pays / short receives), and isolated liquidation. |
| `tests/test_lookahead_and_risk.py` | Next-bar-open fill verification, prefix-invariance look-ahead detector (passing clean & catching leaky strategies), and active risk circuit breakers. |
| `tests/test_strategies_and_e2e.py` | All 8 built-in strategies, multi-symbol + multi-timeframe execution, and bit-identical reproducibility. |
| `tests/test_analytics_and_benchmarks.py` | Exact mathematical verification of metrics and Buy-and-Hold benchmark comparison. |
| `tests/test_research_and_persistence.py` | Grid/Random/Bayesian optimization, rolling/anchored walk-forward OOS isolation, Monte Carlo, bootstrap, sensitivity sweeps, SQLite persistence, and HTML/JSON/CSV/Parquet report exports. |
| `tests/test_cli.py` | End-to-end CLI verification (`version`, `strategies`, `data validate`, `run`, `optimize`, `walk-forward`, `report`, `compare`, `runs`). |
