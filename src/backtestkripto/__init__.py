"""BacktestKripto: event-driven crypto strategy research."""

__version__ = "1.0.0"

from backtestkripto.config import AppConfig, load_config
from backtestkripto.engine import BacktestEngine, BacktestResult

__all__ = ["AppConfig", "BacktestEngine", "BacktestResult", "load_config", "__version__"]
