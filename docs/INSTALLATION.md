# Installation

## Requirements

- Python 3.11 or 3.12+
- `pip` and `git`

## Local Development Setup

```bash
git clone https://github.com/Jampasers/backtestkripto.git
cd backtestkripto

# Recommended: create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install package with dev/test dependencies
python3 -m pip install -e ".[dev]"
```

## Verify Installation

```bash
backtest version
backtest strategies
pytest -v
```

## Optional Exchange API Credentials

Public OHLCV downloads from Binance, Bybit, and OKX do not require API keys. If you need higher rate limits or authenticated read-only endpoints, export credentials via environment variables (never commit keys to config files):

```bash
export BINANCE_API_KEY="your_read_only_key"
export BINANCE_API_SECRET="your_read_only_secret"
```
