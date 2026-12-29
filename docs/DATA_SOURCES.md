# Data Sources & Integrity

## Supported Sources

1. **CCXT Exchanges**: Binance, Bybit, OKX, and any exchange supported by `ccxt` (`CCXTProvider`).
   - Automatic forward pagination across date ranges.
   - Built-in rate limiting (`enableRateLimit=True`) and exponential backoff retries.
   - Optional funding rate history enrichment (`--include-funding`) for perpetual/futures markets.
2. **Local CSV Files**: `LocalCSVProvider` with automatic column alias detection (`open_time`, `date`, `o/h/l/c/v`, `vol`, etc.) and numeric epoch (`s`/`ms`/`us`/`ns`) or ISO-8601 UTC timestamp normalization.
3. **Local Parquet Files**: `LocalParquetProvider` and `MarketDataCache` with incremental append/deduplication.

## Integrity Checks (`validate_ohlcv`)

Every dataset is audited for:
- Empty datasets.
- `NaN` or non-finite values in timestamp or OHLCV columns.
- Duplicate timestamps.
- Non-monotonic (out-of-order) timestamps.
- Zero or negative prices.
- Negative volume.
- OHLC structural violations (`high < low`, `high < max(open, close)`, `low > min(open, close)`).
- Missing candles / time gaps relative to the configured timeframe.

**No-Fabrication Guarantee**: Missing candles are explicitly reported in `DataIntegrityReport.gaps` and warnings, and are **never** silently forward-filled or interpolated with synthetic prices.

## Dataset Fingerprinting

Each dataset receives a deterministic SHA-256 fingerprint (`compute_dataset_fingerprint`) computed from canonical UTC epoch milliseconds and rounded numeric columns, ensuring identical fingerprints across CSV and Parquet storage for full reproducibility.
