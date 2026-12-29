"""Historical market data integrity validation and reporting."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from backtestkripto.core.exceptions import DataIntegrityError
from backtestkripto.utils.timeframes import timeframe_to_timedelta


@dataclass
class DataGap:
    """Represents a missing time interval between consecutive candles."""

    start: datetime
    end: datetime
    missing_bars: int


@dataclass
class DataIntegrityReport:
    """Structured integrity audit of a historical OHLCV dataset."""

    symbol: str
    timeframe: str
    total_rows: int
    start_time: datetime | None
    end_time: datetime | None
    duplicate_timestamps: int = 0
    missing_timestamps: int = 0
    nan_rows: int = 0
    invalid_ohlc_rows: int = 0
    non_positive_price_rows: int = 0
    negative_volume_rows: int = 0
    non_monotonic_rows: int = 0
    gaps: list[DataGap] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    @property
    def is_valid(self) -> bool:
        return len(self.errors) == 0

    @property
    def has_warnings(self) -> bool:
        return len(self.warnings) > 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "symbol": self.symbol,
            "timeframe": self.timeframe,
            "total_rows": self.total_rows,
            "start_time": self.start_time.isoformat() if self.start_time else None,
            "end_time": self.end_time.isoformat() if self.end_time else None,
            "is_valid": self.is_valid,
            "duplicate_timestamps": self.duplicate_timestamps,
            "missing_timestamps": self.missing_timestamps,
            "nan_rows": self.nan_rows,
            "invalid_ohlc_rows": self.invalid_ohlc_rows,
            "non_positive_price_rows": self.non_positive_price_rows,
            "negative_volume_rows": self.negative_volume_rows,
            "non_monotonic_rows": self.non_monotonic_rows,
            "gap_count": len(self.gaps),
            "gaps": [
                {
                    "start": g.start.isoformat(),
                    "end": g.end.isoformat(),
                    "missing_bars": g.missing_bars,
                }
                for g in self.gaps[:50]
            ],
            "warnings": self.warnings,
            "errors": self.errors,
        }


def validate_ohlcv(
    df: pd.DataFrame,
    *,
    symbol: str,
    timeframe: str,
    raise_on_error: bool = False,
) -> DataIntegrityReport:
    """Audit an OHLCV DataFrame for duplicates, gaps, NaNs, and invalid OHLCV invariants."""
    if df.empty:
        report = DataIntegrityReport(
            symbol=symbol,
            timeframe=timeframe,
            total_rows=0,
            start_time=None,
            end_time=None,
            errors=["Dataset is empty."],
        )
        if raise_on_error:
            raise DataIntegrityError(f"{symbol} ({timeframe}): Dataset is empty.")
        return report

    ts = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    valid_ts = ts.dropna()
    start_time = valid_ts.min().to_pydatetime() if not valid_ts.empty else None
    end_time = valid_ts.max().to_pydatetime() if not valid_ts.empty else None

    report = DataIntegrityReport(
        symbol=symbol,
        timeframe=timeframe,
        total_rows=len(df),
        start_time=start_time,
        end_time=end_time,
    )

    # 1. NaN / non-finite checks
    ohlcv_cols = ["open", "high", "low", "close", "volume"]
    finite_mask = np.isfinite(df[ohlcv_cols].to_numpy(dtype=float))
    nan_rows = int((~finite_mask.all(axis=1) | ts.isna().to_numpy()).sum())
    report.nan_rows = nan_rows
    if nan_rows > 0:
        report.errors.append(f"Found {nan_rows} rows with NaN or non-finite OHLCV/timestamp values.")

    # 2. Duplicate timestamps
    dup_count = int(ts.duplicated().sum())
    report.duplicate_timestamps = dup_count
    if dup_count > 0:
        report.errors.append(f"Found {dup_count} duplicate candle timestamps.")

    # 3. Non-monotonic timestamps
    diffs = ts.diff().dropna()
    non_mono = int((diffs < pd.Timedelta(0)).sum())
    report.non_monotonic_rows = non_mono
    if non_mono > 0:
        report.errors.append(f"Found {non_mono} out-of-order (non-monotonic) timestamps.")

    # 4. Non-positive prices
    price_cols = ["open", "high", "low", "close"]
    non_pos = int((df[price_cols] <= 0).any(axis=1).sum())
    report.non_positive_price_rows = non_pos
    if non_pos > 0:
        report.errors.append(f"Found {non_pos} rows with zero or negative prices.")

    # 5. Negative volume
    neg_vol = int((df["volume"] < 0).sum())
    report.negative_volume_rows = neg_vol
    if neg_vol > 0:
        report.errors.append(f"Found {neg_vol} rows with negative volume.")

    # 6. OHLC consistency: high >= max(open, close, low) and low <= min(open, close, high)
    max_oc = np.maximum(df["open"].to_numpy(dtype=float), df["close"].to_numpy(dtype=float))
    min_oc = np.minimum(df["open"].to_numpy(dtype=float), df["close"].to_numpy(dtype=float))
    high_arr = df["high"].to_numpy(dtype=float)
    low_arr = df["low"].to_numpy(dtype=float)
    invalid_ohlc = int(((high_arr < low_arr) | (high_arr < max_oc) | (low_arr > min_oc)).sum())
    report.invalid_ohlc_rows = invalid_ohlc
    if invalid_ohlc > 0:
        report.errors.append(
            f"Found {invalid_ohlc} rows violating OHLC bounds (high < low or open/close outside [low, high])."
        )

    # 7. Missing candles and gap detection
    expected_delta = pd.Timedelta(timeframe_to_timedelta(timeframe))
    sorted_ts = valid_ts.drop_duplicates().sort_values().reset_index(drop=True)
    if len(sorted_ts) > 1:
        step_diffs = sorted_ts.diff().dropna()
        gap_indices = step_diffs[step_diffs > expected_delta].index
        total_missing = 0
        for idx in gap_indices:
            prev_ts = sorted_ts.iloc[idx - 1].to_pydatetime()
            curr_ts = sorted_ts.iloc[idx].to_pydatetime()
            delta = step_diffs.loc[idx]
            missing = max(1, int(round(delta / expected_delta)) - 1)
            total_missing += missing
            report.gaps.append(DataGap(start=prev_ts, end=curr_ts, missing_bars=missing))
        report.missing_timestamps = total_missing
        if total_missing > 0:
            report.warnings.append(
                f"Detected {len(report.gaps)} gap(s) totaling {total_missing} missing '{timeframe}' candles. "
                "Missing bars are NOT fabricated."
            )

    if raise_on_error and not report.is_valid:
        raise DataIntegrityError(
            f"Data validation failed for {symbol} ({timeframe}): " + "; ".join(report.errors)
        )

    return report
