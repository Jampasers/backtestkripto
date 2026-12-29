"""Historical OHLCV loading, validation, caching, and exchange downloads."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = ["timestamp", "open", "high", "low", "close", "volume"]


def normalize_ohlcv(frame: pd.DataFrame, *, strict: bool = True) -> pd.DataFrame:
    if frame.empty:
        raise ValueError("OHLCV dataset is empty")
    df = frame.copy()
    if "timestamp" not in df.columns:
        if isinstance(df.index, pd.DatetimeIndex):
            df = df.reset_index().rename(columns={frame.index.name or "index": "timestamp"})
        else:
            raise ValueError("OHLCV data needs a timestamp column or DatetimeIndex")
    missing = set(REQUIRED_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Missing OHLCV columns: {', '.join(sorted(missing))}")
    raw_ts = df["timestamp"]
    if pd.api.types.is_numeric_dtype(raw_ts):
        finite = pd.to_numeric(raw_ts, errors="coerce").dropna()
        magnitude = float(finite.abs().median()) if len(finite) else 0.0
        unit = "ns" if magnitude > 1e17 else "us" if magnitude > 1e14 else "ms" if magnitude > 1e11 else "s"
        ts = pd.to_datetime(raw_ts, unit=unit, utc=True, errors="coerce")
    else:
        ts = pd.to_datetime(raw_ts, utc=True, errors="coerce")
    if ts.isna().any():
        raise ValueError("Invalid or missing timestamps")
    df["timestamp"] = ts
    for col in REQUIRED_COLUMNS[1:]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    values = df[REQUIRED_COLUMNS[1:]].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("OHLCV contains non-numeric, missing, or non-finite values")
    df = df[REQUIRED_COLUMNS].sort_values("timestamp").drop_duplicates("timestamp", keep="last")
    if (df[["open", "high", "low", "close"]] <= 0).any().any():
        raise ValueError("OHLC prices must be positive")
    if (df["volume"] < 0).any():
        raise ValueError("Volume cannot be negative")
    invalid = (
        (df["high"] < df[["open", "close", "low"]].max(axis=1))
        | (df["low"] > df[["open", "close", "high"]].min(axis=1))
    )
    if invalid.any():
        raise ValueError(f"Invalid OHLC candle geometry at {int(invalid.sum())} row(s)")
    return df.reset_index(drop=True)


def load_ohlcv(path: str | Path, *, strict: bool = True) -> pd.DataFrame:
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Dataset not found: {file_path}")
    if file_path.suffix.lower() == ".csv":
        frame = pd.read_csv(file_path)
    elif file_path.suffix.lower() in {".parquet", ".pq"}:
        frame = pd.read_parquet(file_path)
    else:
        raise ValueError("Supported formats are CSV and Parquet")
    return normalize_ohlcv(frame, strict=strict)


def save_ohlcv(frame: pd.DataFrame, path: str | Path) -> Path:
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    normalized = normalize_ohlcv(frame)
    if file_path.suffix.lower() == ".csv":
        normalized.to_csv(file_path, index=False)
    elif file_path.suffix.lower() in {".parquet", ".pq"}:
        normalized.to_parquet(file_path, index=False)
    else:
        raise ValueError("Output extension must be .csv or .parquet")
    return file_path


def validate_dataset(frame: pd.DataFrame, timeframe: str | None = None) -> dict[str, Any]:
    duplicate_count = int(frame["timestamp"].duplicated().sum()) if "timestamp" in frame.columns else 0
    df = normalize_ohlcv(frame)
    deltas = df["timestamp"].diff().dropna()
    report: dict[str, Any] = {
        "rows": len(df),
        "start": df["timestamp"].iloc[0].isoformat(),
        "end": df["timestamp"].iloc[-1].isoformat(),
        "duplicate_timestamps": duplicate_count,
        "missing_intervals": 0,
        "min_volume": float(df["volume"].min()),
    }
    if timeframe:
        from backtestkripto.indicators import timeframe_delta
        report["missing_intervals"] = int((deltas > timeframe_delta(timeframe) * 1.5).sum())
        report["timeframe"] = timeframe
    return report


def download_ohlcv(
    exchange_id: str,
    symbol: str,
    timeframe: str,
    start: str,
    end: str,
    *,
    market_type: str = "spot",
    limit: int = 1000,
    retries: int = 5,
) -> pd.DataFrame:
    """Paginated CCXT downloader. Missing bars are never fabricated."""
    try:
        import ccxt
    except ImportError as exc:
        raise RuntimeError("Install dependencies with: pip install -e '.[dev]'") from exc
    exchange_class = getattr(ccxt, exchange_id, None)
    if exchange_class is None:
        raise ValueError(f"Unsupported CCXT exchange: {exchange_id}")
    options = {"defaultType": "swap" if market_type == "perpetual" else "spot"}
    exchange = exchange_class({"enableRateLimit": True, "options": options})
    start_ts, end_ts = pd.Timestamp(start), pd.Timestamp(end)
    start_ts = start_ts.tz_localize("UTC") if start_ts.tzinfo is None else start_ts.tz_convert("UTC")
    end_ts = end_ts.tz_localize("UTC") if end_ts.tzinfo is None else end_ts.tz_convert("UTC")
    cursor, end_ms = int(start_ts.timestamp() * 1000), int(end_ts.timestamp() * 1000)
    if cursor >= end_ms:
        raise ValueError("Download start must be before end")
    rows: list[list[float]] = []
    last_cursor = -1
    while cursor < end_ms:
        batch = None
        for attempt in range(retries):
            try:
                batch = exchange.fetch_ohlcv(symbol, timeframe=timeframe, since=cursor, limit=limit)
                break
            except Exception:
                if attempt + 1 >= retries:
                    raise
                time.sleep(min(2**attempt, 30))
        if not batch:
            break
        rows.extend(row for row in batch if cursor <= row[0] < end_ms)
        newest = int(batch[-1][0])
        if newest <= last_cursor or newest < cursor:
            raise RuntimeError("Exchange pagination did not advance")
        last_cursor, cursor = newest, newest + 1
        if len(batch) < limit:
            break
    if not rows:
        raise ValueError("Exchange returned no candles for the requested range")
    return normalize_ohlcv(pd.DataFrame(rows, columns=REQUIRED_COLUMNS))


def synthetic_ohlcv(bars: int = 3000, *, seed: int = 42, start: str = "2023-01-01", timeframe: str = "1h") -> pd.DataFrame:
    """Deterministic synthetic data for smoke tests only."""
    if bars < 100:
        raise ValueError("Synthetic dataset must contain at least 100 bars")
    rng = np.random.default_rng(seed)
    returns = rng.normal(0.00015, 0.012, bars)
    close = 30_000 * np.exp(np.cumsum(returns))
    open_ = np.r_[close[0], close[:-1]]
    spread = np.abs(rng.normal(0.004, 0.002, bars))
    high = np.maximum(open_, close) * (1 + spread)
    low = np.minimum(open_, close) * (1 - spread)
    volume = rng.lognormal(4.5, 0.6, bars)
    from backtestkripto.indicators import timeframe_delta
    timestamps = pd.date_range(start=start, periods=bars, freq=timeframe_delta(timeframe), tz="UTC")
    return normalize_ohlcv(pd.DataFrame({"timestamp": timestamps, "open": open_, "high": high, "low": low, "close": close, "volume": volume}))
