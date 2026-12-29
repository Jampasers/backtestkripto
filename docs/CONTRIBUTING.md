# Contributing

## Development Workflow

1. Fork or branch from `main`.
2. Install development dependencies: `python3 -m pip install -e ".[dev]"`.
3. Keep modules focused and typed—avoid giant monolithic files.
4. Write unit and regression tests for every new indicator, execution rule, or strategy.
5. Verify all quality gates pass before opening a pull request:
   ```bash
   pytest -v
   ruff check src tests benchmarks
   mypy src/backtestkripto
   ```

## Engineering Principles

- **Correctness over feature count**: Preserve accounting invariants and zero look-ahead bias.
- **No fabricated data**: Missing historical candles must be surfaced, never silently interpolated.
- **No live trading**: Never add real-money order execution endpoints to this repository.
