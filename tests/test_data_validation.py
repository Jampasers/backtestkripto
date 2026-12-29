"""Tests for data normalization, integrity validation, gap detection, and Parquet/CSV providers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from backtestkripto.core.exceptions import DataIntegrityError
from backtestkripto.data import (
    LocalCSVProvider,
    LocalParquetProvider,
    MarketDataCache,
    compute_dataset_fingerprint,
    generate_synthetic_ohlcv,
    normalize_ohlcv_dataframe,
    validate_ohlcv,
)


def test_clean_dataset_passes_validation(btc_df: pd.DataFrame) -> None:
    report = validate_ohlcv(btc_df, symbol="BTC/USDT", timeframe="1h")
    assert report.is_valid
    assert report.duplicate_timestamps == 0
    assert report.missing_timestamps == 0
    assert report.invalid_ohlc_rows == 0
    assert report.gaps == []


def test_detects_duplicates_gaps_and_invalid_ohlcv() -> None:
    df = generate_synthetic_ohlcv(n_bars=30, timeframe="1h", seed=7)
    # Remove bars 10, 11, 12 to create a 3-bar gap (must NOT be fabricated)
    df = df.drop(index=[10, 11, 12]).reset_index(drop=True)
    # Inject a duplicate row
    df = pd.concat([df, df.iloc[[5]]], ignore_index=True)
    # Corrupt OHLC invariant (high < low) and negative volume
    df.loc[2, "high"] = df.loc[2, "low"] - 10.0
    df.loc[3, "volume"] = -5.0
    df.loc[4, "close"] = np.nan

    report = validate_ohlcv(df, symbol="BTC/USDT", timeframe="1h")
    assert not report.is_valid
    assert report.duplicate_timestamps == 1
    assert report.missing_timestamps == 3
    assert len(report.gaps) == 1
    assert report.gaps[0].missing_bars == 3
    assert report.invalid_ohlc_rows >= 1
    assert report.negative_volume_rows == 1
    assert report.nan_rows >= 1

    with pytest.raises(DataIntegrityError):
        validate_ohlcv(df, symbol="BTC/USDT", timeframe="1h", raise_on_error=True)


def test_csv_parquet_providers_and_incremental_cache(tmp_path) -> None:
    df = generate_synthetic_ohlcv(n_bars=50, timeframe="1h", seed=11)
    csv_path = tmp_path / "btc.csv"
    pq_path = tmp_path / "btc.parquet"
    df.to_csv(csv_path, index=False)
    df.to_parquet(pq_path, index=False)

    loaded_csv = LocalCSVProvider(csv_path).fetch_ohlcv("BTC/USDT", "1h")
    loaded_pq = LocalParquetProvider(pq_path).fetch_ohlcv("BTC/USDT", "1h")
    assert len(loaded_csv) == 50
    assert len(loaded_pq) == 50
    assert compute_dataset_fingerprint(loaded_csv) == compute_dataset_fingerprint(loaded_pq)

    cache = MarketDataCache(tmp_path / "cache")
    cache.save(df.iloc[:30], "binance", "BTC/USDT", "1h", incremental=True)
    cache.save(df.iloc[25:], "binance", "BTC/USDT", "1h", incremental=True)
    merged = cache.load("binance", "BTC/USDT", "1h")
    assert merged is not None
    assert len(merged) == 50


def test_normalizer_handles_ms_timestamps_and_aliases() -> None:
    raw = pd.DataFrame(
        {
            "open_time": [1704067200000, 1704070800000],
            "o": [100.0, 101.0],
            "h": [102.0, 103.0],
            "l": [99.0, 100.0],
            "c": [101.0, 102.0],
            "vol": [10.0, 12.0],
        }
    )
    norm = normalize_ohlcv_dataframe(raw)
    assert list(norm.columns) == ["timestamp", "open", "high", "low", "close", "volume"]
    assert str(norm["timestamp"].dt.tz) == "UTC"
