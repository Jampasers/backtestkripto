"""Market data ingestion, normalization, caching, and validation."""

from backtestkripto.data.normalizer import normalize_ohlcv_dataframe
from backtestkripto.data.providers import (
    CCXTProvider,
    LocalCSVProvider,
    LocalParquetProvider,
    MarketDataProvider,
    load_market_data,
)
from backtestkripto.data.storage import MarketDataCache, compute_dataset_fingerprint
from backtestkripto.data.synthetic import generate_synthetic_ohlcv
from backtestkripto.data.validator import DataGap, DataIntegrityReport, validate_ohlcv

__all__ = [
    "CCXTProvider",
    "DataGap",
    "DataIntegrityReport",
    "LocalCSVProvider",
    "LocalParquetProvider",
    "MarketDataCache",
    "MarketDataProvider",
    "compute_dataset_fingerprint",
    "generate_synthetic_ohlcv",
    "load_market_data",
    "normalize_ohlcv_dataframe",
    "validate_ohlcv",
]
