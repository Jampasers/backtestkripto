"""Domain exception hierarchy for BacktestKripto."""


class BacktestKriptoError(Exception):
    """Base exception for all BacktestKripto errors."""


class ConfigurationError(BacktestKriptoError):
    """Raised when configuration is invalid or cannot be loaded."""


class DataError(BacktestKriptoError):
    """Raised when market data cannot be fetched, parsed, or loaded."""


class DataIntegrityError(DataError):
    """Raised when market data fails integrity validation."""


class ExecutionError(BacktestKriptoError):
    """Raised when an execution invariant is violated."""


class InsufficientFundsError(ExecutionError):
    """Raised when available cash or margin is insufficient for an order."""


class RiskLimitBreachError(BacktestKriptoError):
    """Raised when a risk control rejects an order or halts trading."""


class StrategyError(BacktestKriptoError):
    """Raised when a strategy fails initialization or execution."""


class LookAheadBiasError(StrategyError):
    """Raised when a strategy attempts to access future market data."""


class PersistenceError(BacktestKriptoError):
    """Raised when reading or writing backtest results fails."""
