from __future__ import annotations

import pandas as pd
import pytest

from backtestkripto.data import (
    load_ohlcv,
    normalize_ohlcv,
    save_ohlcv,
    synthetic_ohlcv,
    validate_dataset,
)


def test_normalize_orders_and_deduplicates(candles):
    messy = pd.concat([candles.iloc[::-1], candles.iloc[[0]]], ignore_index=True)
    normalized = normalize_ohlcv(messy)
    assert normalized.timestamp.is_monotonic_increasing
    assert normalized.timestamp.is_unique
    assert len(normalized) == len(candles)


def test_rejects_invalid_candle_geometry(candles):
    broken = candles.copy()
    broken.loc[0, "high"] = broken.loc[0, "low"] - 1
    with pytest.raises(ValueError, match="geometry"):
        normalize_ohlcv(broken)


def test_csv_roundtrip(tmp_path, candles):
    path = save_ohlcv(candles, tmp_path / "data.csv")
    loaded = load_ohlcv(path)
    assert len(loaded) == len(candles)
    assert loaded.close.iloc[-1] == pytest.approx(candles.close.iloc[-1])


def test_dataset_gap_report(candles):
    broken = candles.drop(index=[20]).reset_index(drop=True)
    report = validate_dataset(broken, "1h")
    assert report["missing_intervals"] == 1


def test_synthetic_is_deterministic():
    a, b = synthetic_ohlcv(150, seed=9), synthetic_ohlcv(150, seed=9)
    pd.testing.assert_frame_equal(a, b)


def test_epoch_millisecond_timestamps_are_supported(candles):
    raw = candles.copy()
    raw["timestamp"] = (raw["timestamp"].astype("int64") // 1_000_000).astype("int64")
    normalized = normalize_ohlcv(raw)
    assert normalized.timestamp.iloc[0].year == 2023


def test_binance_451_is_reported_as_geographic_restriction():
    from backtestkripto.data import DataDownloadError, _restricted_location_error

    error = _restricted_location_error(
        "binance",
        RuntimeError(
            "451 Client Error: restricted location according to b. Eligibility"
        ),
    )
    assert isinstance(error, DataDownloadError)
    assert "server's public IP" in str(error)
    assert "--exchange okx" in str(error)
    assert "will not retry" in str(error)


def test_non_geographic_provider_errors_are_not_misclassified():
    from backtestkripto.data import _restricted_location_error

    assert _restricted_location_error("okx", RuntimeError("connection timeout")) is None


def test_downloader_continues_when_exchange_caps_page_size(monkeypatch):
    import sys
    from types import SimpleNamespace

    from backtestkripto.data import download_ohlcv

    timestamps = pd.date_range("2024-01-01", periods=5, freq="1h", tz="UTC")
    rows = [
        [
            int(timestamp.timestamp() * 1000),
            100.0 + index,
            102.0 + index,
            99.0 + index,
            101.0 + index,
            10.0,
        ]
        for index, timestamp in enumerate(timestamps)
    ]

    class CappedExchange:
        def __init__(self, config):
            self.closed = False

        def fetch_ohlcv(self, symbol, timeframe, since, limit):
            eligible = [row for row in rows if row[0] >= since]
            return eligible[:2]

        def close(self):
            self.closed = True

    monkeypatch.setitem(sys.modules, "ccxt", SimpleNamespace(fake=CappedExchange))
    result = download_ohlcv(
        "fake",
        "BTC/USDT",
        "1h",
        "2024-01-01",
        "2024-01-01T06:00:00Z",
        limit=1000,
    )
    assert len(result) == 5
    assert result.timestamp.is_monotonic_increasing

