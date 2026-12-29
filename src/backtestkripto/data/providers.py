"""Historical market data providers: CCXT (Binance, Bybit, OKX, etc.), local CSV, local Parquet."""

from __future__ import annotations

import os
import time
from abc import ABC, abstractmethod
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from backtestkripto.core.exceptions import DataError
from backtestkripto.data.normalizer import normalize_ohlcv_dataframe
from backtestkripto.data.storage import MarketDataCache
from backtestkripto.utils.logging import get_logger
from backtestkripto.utils.timeframes import timeframe_to_ms

logger = get_logger("data.providers")


def _parse_utc(dt_str: str | datetime | None) -> datetime | None:
    if dt_str is None:
        return None
    if isinstance(dt_str, datetime):
        return dt_str.astimezone(UTC) if dt_str.tzinfo else dt_str.replace(tzinfo=UTC)
    parsed = datetime.fromisoformat(dt_str.replace("Z", "+00:00"))
    return parsed.astimezone(UTC) if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def _filter_date_range(
    df: pd.DataFrame,
    start_date: str | datetime | None,
    end_date: str | datetime | None,
) -> pd.DataFrame:
    if df.empty:
        return df
    out = df
    start_dt = _parse_utc(start_date)
    end_dt = _parse_utc(end_date)
    if start_dt is not None:
        out = out[out["timestamp"] >= pd.Timestamp(start_dt)]
    if end_dt is not None:
        out = out[out["timestamp"] <= pd.Timestamp(end_dt)]
    return out.reset_index(drop=True)


class MarketDataProvider(ABC):
    """Abstract interface for historical market data sources."""

    @abstractmethod
    def fetch_ohlcv(
        self,
        symbol: str,
        timeframe: str,
        start_date: str | datetime | None = None,
        end_date: str | datetime | None = None,
    ) -> pd.DataFrame:
        """Return normalized UTC OHLCV DataFrame for the requested slice."""


class LocalCSVProvider(MarketDataProvider):
    """Loads historical OHLCV data from a local CSV file."""

    def __init__(self, file_path: str | Path) -> None:
        self.file_path = Path(file_path)

    def fetch_ohlcv(
        self,
        symbol: str,
        timeframe: str,
        start_date: str | datetime | None = None,
        end_date: str | datetime | None = None,
    ) -> pd.DataFrame:
        if not self.file_path.exists():
            raise DataError(f"CSV file not found: {self.file_path}")
        try:
            raw = pd.read_csv(self.file_path)
            df = normalize_ohlcv_dataframe(raw)
        except Exception as exc:
            raise DataError(f"Failed reading CSV {self.file_path}: {exc}") from exc
        return _filter_date_range(df, start_date, end_date)


class LocalParquetProvider(MarketDataProvider):
    """Loads historical OHLCV data from a local Parquet file."""

    def __init__(self, file_path: str | Path) -> None:
        self.file_path = Path(file_path)

    def fetch_ohlcv(
        self,
        symbol: str,
        timeframe: str,
        start_date: str | datetime | None = None,
        end_date: str | datetime | None = None,
    ) -> pd.DataFrame:
        if not self.file_path.exists():
            raise DataError(f"Parquet file not found: {self.file_path}")
        try:
            raw = pd.read_parquet(self.file_path)
            df = normalize_ohlcv_dataframe(raw)
        except Exception as exc:
            raise DataError(f"Failed reading Parquet {self.file_path}: {exc}") from exc
        return _filter_date_range(df, start_date, end_date)


class CCXTProvider(MarketDataProvider):
    """Historical market data downloader supporting Binance, Bybit, OKX, and any CCXT exchange.

    Features automatic pagination, rate-limit handling, exponential backoff retries,
    and optional funding rate enrichment for futures/perpetual markets.
    Never sends live trading orders.
    """

    def __init__(
        self,
        exchange_id: str = "binance",
        market_type: str = "spot",
        *,
        max_retries: int = 5,
        base_backoff_seconds: float = 1.0,
        batch_limit: int = 1000,
        cache: MarketDataCache | None = None,
    ) -> None:
        self.exchange_id = exchange_id.lower()
        self.market_type = market_type.lower()
        self.max_retries = max_retries
        self.base_backoff_seconds = base_backoff_seconds
        self.batch_limit = batch_limit
        self.cache = cache

    def _build_exchange(self) -> Any:
        try:
            import ccxt
        except ImportError as exc:
            raise DataError("ccxt is required for exchange downloads.") from exc

        if not hasattr(ccxt, self.exchange_id):
            raise DataError(f"Unsupported CCXT exchange: '{self.exchange_id}'")

        exchange_cls = getattr(ccxt, self.exchange_id)
        default_type = "swap" if self.market_type in {"futures", "perpetual"} else "spot"

        # Optional read-only API credentials from environment variables only (never hardcoded)
        prefix = self.exchange_id.upper()
        config: dict[str, Any] = {
            "enableRateLimit": True,
            "options": {"defaultType": default_type},
        }
        api_key = os.environ.get(f"{prefix}_API_KEY")
        api_secret = os.environ.get(f"{prefix}_API_SECRET")
        if api_key and api_secret:
            config["apiKey"] = api_key
            config["secret"] = api_secret
        return exchange_cls(config)

    def _call_with_retry(self, fn: Any, *args: Any, **kwargs: Any) -> Any:
        last_exc: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                return fn(*args, **kwargs)
            except Exception as exc:
                last_exc = exc
                sleep_time = self.base_backoff_seconds * (2**attempt)
                logger.warning(
                    "CCXT request failed (%s) on attempt %d/%d; retrying in %.1fs",
                    exc,
                    attempt + 1,
                    self.max_retries,
                    sleep_time,
                )
                time.sleep(sleep_time)
        raise DataError(
            f"CCXT request failed after {self.max_retries} attempts: {last_exc}"
        ) from last_exc

    def fetch_ohlcv(
        self,
        symbol: str,
        timeframe: str,
        start_date: str | datetime | None = None,
        end_date: str | datetime | None = None,
        *,
        include_funding: bool = False,
        use_cache: bool = True,
    ) -> pd.DataFrame:
        start_dt = _parse_utc(start_date)
        end_dt = _parse_utc(end_date) or datetime.now(UTC)

        cached_df: pd.DataFrame | None = None
        if use_cache and self.cache is not None:
            cached_df = self.cache.load(self.exchange_id, symbol, timeframe, self.market_type)
            if cached_df is not None and not cached_df.empty and start_dt is not None:
                c_min = cached_df["timestamp"].min().to_pydatetime()
                c_max = cached_df["timestamp"].max().to_pydatetime()
                if c_min <= start_dt and c_max >= end_dt:
                    return _filter_date_range(cached_df, start_dt, end_dt)

        exchange = self._build_exchange()
        tf_ms = timeframe_to_ms(timeframe)
        since_ms = int(start_dt.timestamp() * 1000) if start_dt else None
        end_ms = int(end_dt.timestamp() * 1000)

        # Incremental update: if cache already has history up to c_max, only fetch newer tail
        if cached_df is not None and not cached_df.empty and start_dt is not None:
            c_min = cached_df["timestamp"].min().to_pydatetime()
            c_max = cached_df["timestamp"].max().to_pydatetime()
            if c_min <= start_dt and c_max < end_dt:
                since_ms = int(c_max.timestamp() * 1000) + tf_ms

        all_rows: list[list[float]] = []
        cursor = since_ms
        while True:
            batch = self._call_with_retry(
                exchange.fetch_ohlcv,
                symbol,
                timeframe=timeframe,
                since=cursor,
                limit=self.batch_limit,
            )
            if not batch:
                break
            all_rows.extend(batch)
            last_ts = int(batch[-1][0])
            if cursor is not None and last_ts <= cursor:
                break
            cursor = last_ts + tf_ms
            if cursor > end_ms or len(batch) < self.batch_limit:
                break

        if not all_rows and cached_df is not None:
            return _filter_date_range(cached_df, start_dt, end_dt)

        df = pd.DataFrame(
            all_rows, columns=["timestamp", "open", "high", "low", "close", "volume"]
        )
        df = normalize_ohlcv_dataframe(df, drop_duplicates=True)

        if include_funding and self.market_type in {"futures", "perpetual"}:
            funding_df = self.fetch_funding_rates(symbol, start_dt, end_dt, exchange=exchange)
            if not funding_df.empty:
                df = pd.merge_asof(
                    df.sort_values("timestamp"),
                    funding_df.sort_values("timestamp"),
                    on="timestamp",
                    direction="backward",
                    tolerance=pd.Timedelta(hours=8),
                )

        if self.cache is not None and not df.empty:
            self.cache.save(
                df,
                self.exchange_id,
                symbol,
                timeframe,
                self.market_type,
                incremental=True,
            )
            merged = self.cache.load(self.exchange_id, symbol, timeframe, self.market_type)
            if merged is not None:
                df = merged

        return _filter_date_range(df, start_dt, end_dt)

    def fetch_funding_rates(
        self,
        symbol: str,
        start_date: str | datetime | None = None,
        end_date: str | datetime | None = None,
        *,
        exchange: Any | None = None,
    ) -> pd.DataFrame:
        """Fetch historical funding rates when supported by the exchange."""
        ex = exchange or self._build_exchange()
        if not ex.has.get("fetchFundingRateHistory", False):
            return pd.DataFrame(columns=["timestamp", "funding_rate"])

        start_dt = _parse_utc(start_date)
        end_dt = _parse_utc(end_date) or datetime.now(UTC)
        since_ms = int(start_dt.timestamp() * 1000) if start_dt else None
        end_ms = int(end_dt.timestamp() * 1000)

        rows: list[dict[str, Any]] = []
        cursor = since_ms
        while True:
            batch = self._call_with_retry(
                ex.fetch_funding_rate_history,
                symbol,
                since=cursor,
                limit=500,
            )
            if not batch:
                break
            for item in batch:
                ts = item.get("timestamp")
                rate = item.get("fundingRate")
                if ts is not None and rate is not None:
                    rows.append({"timestamp": ts, "funding_rate": float(rate)})
            last_ts = int(batch[-1]["timestamp"])
            if cursor is not None and last_ts <= cursor:
                break
            cursor = last_ts + 1
            if cursor > end_ms or len(batch) < 500:
                break

        if not rows:
            return pd.DataFrame(columns=["timestamp", "funding_rate"])
        out = pd.DataFrame(rows)
        out["timestamp"] = pd.to_datetime(out["timestamp"], unit="ms", utc=True)
        return out.drop_duplicates(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)


def load_market_data(
    *,
    exchange: str,
    symbol: str,
    timeframe: str,
    market_type: str = "spot",
    start_date: str | datetime | None = None,
    end_date: str | datetime | None = None,
    data_dir: str | Path = "data/cache",
    local_file: str | Path | None = None,
    allow_download: bool = False,
    include_funding: bool = False,
) -> pd.DataFrame:
    """Resolve and load historical data from local file, Parquet cache, or exchange download."""
    if local_file is not None:
        path = Path(local_file)
        if path.suffix.lower() == ".parquet":
            return LocalParquetProvider(path).fetch_ohlcv(symbol, timeframe, start_date, end_date)
        return LocalCSVProvider(path).fetch_ohlcv(symbol, timeframe, start_date, end_date)

    cache = MarketDataCache(data_dir)
    cached = cache.load(exchange, symbol, timeframe, market_type)
    if cached is not None and not cached.empty and not allow_download:
        return _filter_date_range(cached, start_date, end_date)

    if allow_download:
        provider = CCXTProvider(exchange_id=exchange, market_type=market_type, cache=cache)
        return provider.fetch_ohlcv(
            symbol,
            timeframe,
            start_date=start_date,
            end_date=end_date,
            include_funding=include_funding,
            use_cache=True,
        )

    expected = cache.dataset_path(exchange, symbol, timeframe, market_type)
    raise DataError(
        f"No cached historical data found at {expected}. "
        "Run 'backtest data download' or specify a local CSV/Parquet path in config."
    )
