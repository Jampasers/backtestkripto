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


class DataDownloadError(RuntimeError):
    """Actionable error raised when a market-data provider rejects a download."""


def _restricted_location_error(exchange_id: str, error: Exception) -> DataDownloadError | None:
    detail = str(error)
    lowered = detail.lower()
    if "451" not in lowered and "restricted location" not in lowered and "eligibility" not in lowered:
        return None
    return DataDownloadError(
        f"{exchange_id} rejected this server's public IP with HTTP 451 (restricted location). "
        "This is an exchange-side geographic eligibility restriction, not a BacktestKripto, "
        "Python, or API-key problem. The downloader will not retry this response. "
        "Choose a data provider whose public market-data service is available for your server "
        "location, for example try --exchange okx or --exchange bybit if their terms and "
        "connectivity permit access from this RDP. No VPN or location spoofing is required."
    )


def _is_retryable_exchange_error(error: Exception, ccxt_module: Any) -> bool:
    """Retry transient network/rate-limit/server failures, never permanent 4xx errors."""
    restricted = _restricted_location_error("exchange", error)
    if restricted is not None:
        return False

    status = getattr(error, "http_status_code", None)
    if status is not None:
        try:
            status_code = int(status)
        except (TypeError, ValueError):
            status_code = 0
        if 400 <= status_code < 500 and status_code != 429:
            return False
        if status_code == 429 or status_code >= 500:
            return True

    retryable_names = (
        "NetworkError",
        "RequestTimeout",
        "RateLimitExceeded",
        "DDoSProtection",
        "ExchangeNotAvailable",
    )
    retryable_types = tuple(
        error_type
        for name in retryable_names
        if isinstance((error_type := getattr(ccxt_module, name, None)), type)
    )
    return bool(retryable_types) and isinstance(error, retryable_types)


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
    """Paginated CCXT downloader with bounded retries and clear provider errors."""
    try:
        import ccxt
    except ImportError as exc:
        raise RuntimeError("Install dependencies with: pip install -e '.[dev]'") from exc

    if market_type not in {"spot", "perpetual"}:
        raise ValueError("market_type must be 'spot' or 'perpetual'")
    if limit < 1 or retries < 1:
        raise ValueError("limit and retries must be positive")
    if not symbol.strip():
        raise ValueError("symbol must not be empty")

    exchange_class = getattr(ccxt, exchange_id, None)
    if exchange_class is None:
        supported = ", ".join(
            candidate
            for candidate in ("binance", "bybit", "okx", "kraken", "coinbase")
            if getattr(ccxt, candidate, None) is not None
        )
        raise ValueError(
            f"Unsupported CCXT exchange '{exchange_id}'. Common exchange ids: {supported}"
        )

    options = {"defaultType": "swap" if market_type == "perpetual" else "spot"}
    exchange = exchange_class({"enableRateLimit": True, "options": options})

    try:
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
                    batch = exchange.fetch_ohlcv(
                        symbol,
                        timeframe=timeframe,
                        since=cursor,
                        limit=limit,
                    )
                    break
                except Exception as exc:
                    restricted_error = _restricted_location_error(exchange_id, exc)
                    if restricted_error is not None:
                        raise restricted_error from exc

                    retryable = _is_retryable_exchange_error(exc, ccxt)
                    if not retryable:
                        raise DataDownloadError(
                            f"{exchange_id} rejected the OHLCV request for {symbol} "
                            f"({timeframe}): {exc}"
                        ) from exc
                    if attempt + 1 >= retries:
                        raise DataDownloadError(
                            f"{exchange_id} could not provide OHLCV data for {symbol} "
                            f"after {retries} attempts: {exc}"
                        ) from exc
                    time.sleep(min(2**attempt, 30))

            if not batch:
                break

            rows.extend(row for row in batch if cursor <= row[0] < end_ms)
            newest = int(batch[-1][0])
            if newest <= last_cursor or newest < cursor:
                raise DataDownloadError(
                    f"{exchange_id} pagination did not advance while downloading {symbol}. "
                    "Check exchange support for this symbol and timeframe."
                )
            last_cursor, cursor = newest, newest + 1
            # Some exchanges enforce a per-request candle cap lower than the requested limit.
            # Continue until the requested time range is exhausted or the exchange returns no data.
    finally:
        close = getattr(exchange, "close", None)
        if callable(close):
            try:
                close()
            except Exception:
                pass

    if not rows:
        raise DataDownloadError(
            f"{exchange_id} returned no candles for {symbol} from {start} to {end}. "
            "Check symbol, market type, timeframe, date range, and provider availability."
        )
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
