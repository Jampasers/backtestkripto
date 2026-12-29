"""Local Parquet/CSV dataset caching, incremental updates, and fingerprinting."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from backtestkripto.data.normalizer import normalize_ohlcv_dataframe


def sanitize_symbol(symbol: str) -> str:
    """Convert trading pair like 'BTC/USDT:USDT' into a safe filename token."""
    return symbol.replace("/", "_").replace(":", "_").replace(" ", "")


def compute_dataset_fingerprint(df: pd.DataFrame) -> str:
    """Compute a deterministic SHA-256 fingerprint invariant across CSV/Parquet serialization."""
    hasher = hashlib.sha256()
    cols = list(df.columns)
    hasher.update(",".join(cols).encode("utf-8"))
    if not df.empty:
        for col in cols:
            hasher.update(col.encode("utf-8"))
            if col == "timestamp":
                ts = pd.to_datetime(df[col], utc=True)
                ms = np.array([int(t.timestamp() * 1000) for t in ts], dtype=np.int64)
                hasher.update(ms.tobytes())
            elif pd.api.types.is_numeric_dtype(df[col]):
                arr = np.round(df[col].to_numpy(dtype=np.float64), 6)
                hasher.update(arr.tobytes())
            else:
                hasher.update("\n".join(df[col].astype(str).tolist()).encode("utf-8"))
    return hasher.hexdigest()


class MarketDataCache:
    """Manages cached Parquet datasets with incremental append/merge support."""

    def __init__(self, base_dir: str | Path = "data/cache") -> None:
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def dataset_path(
        self,
        exchange: str,
        symbol: str,
        timeframe: str,
        market_type: str = "spot",
    ) -> Path:
        safe_sym = sanitize_symbol(symbol)
        return self.base_dir / exchange.lower() / market_type.lower() / f"{safe_sym}_{timeframe}.parquet"

    def load(
        self,
        exchange: str,
        symbol: str,
        timeframe: str,
        market_type: str = "spot",
    ) -> pd.DataFrame | None:
        path = self.dataset_path(exchange, symbol, timeframe, market_type)
        if not path.exists():
            return None
        df = pd.read_parquet(path)
        return normalize_ohlcv_dataframe(df)

    def save(
        self,
        df: pd.DataFrame,
        exchange: str,
        symbol: str,
        timeframe: str,
        market_type: str = "spot",
        incremental: bool = True,
    ) -> Path:
        path = self.dataset_path(exchange, symbol, timeframe, market_type)
        path.parent.mkdir(parents=True, exist_ok=True)
        normalized = normalize_ohlcv_dataframe(df, drop_duplicates=True)

        if incremental and path.exists():
            existing = pd.read_parquet(path)
            combined = pd.concat([existing, normalized], ignore_index=True)
            normalized = normalize_ohlcv_dataframe(combined, drop_duplicates=True)

        normalized.to_parquet(path, index=False)
        return path
