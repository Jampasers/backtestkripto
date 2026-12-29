"""OHLCV and market data normalization utilities."""

from __future__ import annotations

import pandas as pd

REQUIRED_OHLCV_COLUMNS = ("timestamp", "open", "high", "low", "close", "volume")
OPTIONAL_MARKET_COLUMNS = ("funding_rate", "open_interest", "mark_price", "index_price")

_COLUMN_ALIASES: dict[str, str] = {
    "time": "timestamp",
    "date": "timestamp",
    "datetime": "timestamp",
    "open_time": "timestamp",
    "ts": "timestamp",
    "o": "open",
    "h": "high",
    "l": "low",
    "c": "close",
    "v": "volume",
    "vol": "volume",
    "base_volume": "volume",
    "funding": "funding_rate",
    "oi": "open_interest",
}


def normalize_ohlcv_dataframe(
    df: pd.DataFrame,
    *,
    drop_duplicates: bool = False,
) -> pd.DataFrame:
    """Normalize an OHLCV DataFrame into canonical UTC-indexed schema.

    Never fabricates or interpolates missing prices.
    """
    if df.empty:
        cols = list(REQUIRED_OHLCV_COLUMNS)
        empty = pd.DataFrame(columns=cols)
        empty["timestamp"] = pd.to_datetime(empty["timestamp"], utc=True)
        return empty

    out = df.copy()
    if "timestamp" not in out.columns and isinstance(out.index, pd.DatetimeIndex):
        out = out.reset_index().rename(columns={out.index.name or "index": "timestamp"})

    rename_map: dict[str, str] = {}
    for col in out.columns:
        lowered = str(col).strip().lower()
        if lowered in _COLUMN_ALIASES and _COLUMN_ALIASES[lowered] not in out.columns:
            rename_map[col] = _COLUMN_ALIASES[lowered]
        elif lowered != col and lowered in (*REQUIRED_OHLCV_COLUMNS, *OPTIONAL_MARKET_COLUMNS):
            rename_map[col] = lowered
    if rename_map:
        out = out.rename(columns=rename_map)

    missing_cols = [c for c in REQUIRED_OHLCV_COLUMNS if c not in out.columns]
    if missing_cols:
        raise ValueError(f"Missing required OHLCV columns: {missing_cols}")

    ts = out["timestamp"]
    if pd.api.types.is_numeric_dtype(ts):
        # Heuristic: > 1e12 is milliseconds, > 1e15 is microseconds/nanoseconds, else seconds
        max_val = float(ts.dropna().max()) if not ts.dropna().empty else 0.0
        if max_val > 1e17:
            unit = "ns"
        elif max_val > 1e14:
            unit = "us"
        elif max_val > 1e11:
            unit = "ms"
        else:
            unit = "s"
        out["timestamp"] = pd.to_datetime(ts, unit=unit, utc=True)
    else:
        out["timestamp"] = pd.to_datetime(ts, utc=True, errors="coerce")

    for col in ("open", "high", "low", "close", "volume"):
        out[col] = pd.to_numeric(out[col], errors="coerce").astype("float64")

    for col in OPTIONAL_MARKET_COLUMNS:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce").astype("float64")

    keep_cols = [
        c for c in (*REQUIRED_OHLCV_COLUMNS, *OPTIONAL_MARKET_COLUMNS) if c in out.columns
    ]
    out = out[keep_cols].sort_values("timestamp", kind="mergesort")
    if drop_duplicates:
        out = out.drop_duplicates(subset=["timestamp"], keep="last")
    return out.reset_index(drop=True)
