"""Compare optimization throughput at different process counts on the same dataset."""

from __future__ import annotations

import argparse
import time

from backtestkripto.config import load_config
from backtestkripto.data import load_ohlcv
from backtestkripto.research import optimize


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--workers", default="1,4,8,12,16")
    parser.add_argument("--trials", type=int, default=24)
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("--trials must be positive")
    config = load_config(args.config)
    market_data = {config.backtest.symbols[0]: load_ohlcv(args.data)}
    grid = {}
    for key, value in config.strategy.parameters.items():
        if isinstance(value, int) and key not in {"atr_period"}:
            grid[key] = sorted({max(2, value - 4), value, value + 4})
    if not grid:
        raise SystemExit("No integer strategy parameters available for benchmark.")
    for worker_count in [int(value) for value in args.workers.split(",")]:
        if worker_count < 1:
            raise SystemExit("Worker counts must be positive.")
        started = time.perf_counter()
        optimize(config, market_data, grid, method="random", n_trials=args.trials, workers=worker_count)
        elapsed = time.perf_counter() - started
        print(
            f"workers={worker_count:>2} elapsed={elapsed:>8.2f}s "
            f"trials={args.trials:>4} throughput={args.trials / elapsed:>8.2f} trials/s"
        )


if __name__ == "__main__":
    main()
