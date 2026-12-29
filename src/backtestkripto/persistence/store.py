"""SQLite backtest result persistence layer (PostgreSQL-ready relational schema)."""

from __future__ import annotations

import json
import sqlite3
from abc import ABC, abstractmethod
from datetime import datetime
from pathlib import Path
from typing import Any

from backtestkripto.core.exceptions import PersistenceError
from backtestkripto.engine.backtester import BacktestResult


class ResultStore(ABC):
    """Abstract persistence interface designed to support SQLite and PostgreSQL backends."""

    @abstractmethod
    def save_run(self, result: BacktestResult) -> str:
        """Persist a completed BacktestResult and return its run_id."""

    @abstractmethod
    def get_run(self, run_id: str) -> dict[str, Any]:
        """Load a persisted backtest run with trades and equity snapshots."""

    @abstractmethod
    def list_runs(self, limit: int = 50) -> list[dict[str, Any]]:
        """List recent backtest runs."""

    @abstractmethod
    def save_optimization(
        self,
        opt_id: str,
        strategy_name: str,
        method: str,
        metric: str,
        config_snapshot: dict[str, Any],
        trials: list[dict[str, Any]],
    ) -> str:
        """Persist parameter optimization trials."""


class SQLiteStore(ResultStore):
    """SQLite-backed reproducible backtest store."""

    def __init__(self, db_path: str | Path = "backtest_results.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS runs (
                    run_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    name TEXT NOT NULL,
                    strategy_name TEXT NOT NULL,
                    strategy_version TEXT NOT NULL,
                    exchange TEXT NOT NULL,
                    market_type TEXT NOT NULL,
                    symbols_json TEXT NOT NULL,
                    timeframe TEXT NOT NULL,
                    initial_capital REAL NOT NULL,
                    final_equity REAL NOT NULL,
                    seed INTEGER NOT NULL,
                    software_version TEXT NOT NULL,
                    config_json TEXT NOT NULL,
                    dataset_fingerprints_json TEXT NOT NULL,
                    validation_json TEXT NOT NULL,
                    metrics_json TEXT NOT NULL,
                    benchmark_json TEXT NOT NULL,
                    benchmark_comparison_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS trades (
                    trade_id TEXT NOT NULL,
                    run_id TEXT NOT NULL,
                    position_id TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    side TEXT NOT NULL,
                    entry_time TEXT NOT NULL,
                    exit_time TEXT NOT NULL,
                    entry_price REAL NOT NULL,
                    exit_price REAL NOT NULL,
                    quantity REAL NOT NULL,
                    gross_pnl REAL NOT NULL,
                    commission REAL NOT NULL,
                    funding_pnl REAL NOT NULL,
                    slippage_cost REAL NOT NULL,
                    net_pnl REAL NOT NULL,
                    return_pct REAL NOT NULL,
                    r_multiple REAL,
                    holding_seconds REAL NOT NULL,
                    exit_reason TEXT NOT NULL,
                    is_partial INTEGER NOT NULL,
                    leverage REAL NOT NULL,
                    PRIMARY KEY (run_id, trade_id),
                    FOREIGN KEY (run_id) REFERENCES runs(run_id)
                );

                CREATE TABLE IF NOT EXISTS equity_snapshots (
                    run_id TEXT NOT NULL,
                    seq INTEGER NOT NULL,
                    timestamp TEXT NOT NULL,
                    cash REAL NOT NULL,
                    equity REAL NOT NULL,
                    unrealized_pnl REAL NOT NULL,
                    realized_pnl REAL NOT NULL,
                    margin_used REAL NOT NULL,
                    gross_exposure REAL NOT NULL,
                    net_exposure REAL NOT NULL,
                    open_positions INTEGER NOT NULL,
                    drawdown REAL NOT NULL,
                    drawdown_pct REAL NOT NULL,
                    PRIMARY KEY (run_id, seq),
                    FOREIGN KEY (run_id) REFERENCES runs(run_id)
                );

                CREATE TABLE IF NOT EXISTS optimization_runs (
                    opt_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    strategy_name TEXT NOT NULL,
                    method TEXT NOT NULL,
                    metric TEXT NOT NULL,
                    config_json TEXT NOT NULL,
                    trials_json TEXT NOT NULL
                );
                """
            )

    def save_run(self, result: BacktestResult) -> str:
        try:
            with self._connect() as conn:
                validation_dict = {
                    sym: rep.to_dict() for sym, rep in result.validation_reports.items()
                }
                conn.execute(
                    """
                    INSERT OR REPLACE INTO runs (
                        run_id, created_at, name, strategy_name, strategy_version,
                        exchange, market_type, symbols_json, timeframe,
                        initial_capital, final_equity, seed, software_version,
                        config_json, dataset_fingerprints_json, validation_json,
                        metrics_json, benchmark_json, benchmark_comparison_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        result.run_id,
                        result.created_at.isoformat(),
                        result.config.backtest.name,
                        result.strategy_name,
                        result.strategy_version,
                        result.config.backtest.exchange,
                        result.config.backtest.market_type.value,
                        json.dumps(result.config.backtest.symbols),
                        result.config.backtest.timeframe,
                        float(result.config.backtest.initial_capital),
                        float(result.metrics.get("final_equity", result.config.backtest.initial_capital)),
                        int(result.seed),
                        result.software_version,
                        result.config.model_dump_json(),
                        json.dumps(result.dataset_fingerprints),
                        json.dumps(validation_dict),
                        json.dumps(result.metrics),
                        json.dumps(result.benchmark),
                        json.dumps(result.benchmark_comparison),
                    ),
                )

                conn.execute("DELETE FROM trades WHERE run_id = ?", (result.run_id,))
                conn.executemany(
                    """
                    INSERT INTO trades (
                        trade_id, run_id, position_id, symbol, side, entry_time, exit_time,
                        entry_price, exit_price, quantity, gross_pnl, commission, funding_pnl,
                        slippage_cost, net_pnl, return_pct, r_multiple, holding_seconds,
                        exit_reason, is_partial, leverage
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            t.trade_id,
                            result.run_id,
                            t.position_id,
                            t.symbol,
                            t.side.value,
                            t.entry_time.isoformat(),
                            t.exit_time.isoformat(),
                            t.entry_price,
                            t.exit_price,
                            t.quantity,
                            t.gross_pnl,
                            t.commission,
                            t.funding_pnl,
                            t.slippage_cost,
                            t.net_pnl,
                            t.return_pct,
                            t.r_multiple,
                            t.holding_seconds,
                            t.exit_reason,
                            1 if t.is_partial else 0,
                            t.leverage,
                        )
                        for t in result.trades
                    ],
                )

                conn.execute("DELETE FROM equity_snapshots WHERE run_id = ?", (result.run_id,))
                conn.executemany(
                    """
                    INSERT INTO equity_snapshots (
                        run_id, seq, timestamp, cash, equity, unrealized_pnl, realized_pnl,
                        margin_used, gross_exposure, net_exposure, open_positions,
                        drawdown, drawdown_pct
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            result.run_id,
                            idx,
                            s.timestamp.isoformat(),
                            s.cash,
                            s.equity,
                            s.unrealized_pnl,
                            s.realized_pnl,
                            s.margin_used,
                            s.gross_exposure,
                            s.net_exposure,
                            s.open_positions,
                            s.drawdown,
                            s.drawdown_pct,
                        )
                        for idx, s in enumerate(result.equity_curve)
                    ],
                )
            return result.run_id
        except Exception as exc:
            raise PersistenceError(f"Failed saving backtest run '{result.run_id}': {exc}") from exc

    def get_run(self, run_id: str) -> dict[str, Any]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
            if row is None:
                raise PersistenceError(f"Run ID '{run_id}' not found in {self.db_path}")

            trades = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM trades WHERE run_id = ? ORDER BY entry_time", (run_id,)
                ).fetchall()
            ]
            equity = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM equity_snapshots WHERE run_id = ? ORDER BY seq", (run_id,)
                ).fetchall()
            ]

            return {
                "run_id": row["run_id"],
                "created_at": row["created_at"],
                "name": row["name"],
                "strategy_name": row["strategy_name"],
                "strategy_version": row["strategy_version"],
                "exchange": row["exchange"],
                "market_type": row["market_type"],
                "symbols": json.loads(row["symbols_json"]),
                "timeframe": row["timeframe"],
                "initial_capital": row["initial_capital"],
                "final_equity": row["final_equity"],
                "seed": row["seed"],
                "software_version": row["software_version"],
                "config": json.loads(row["config_json"]),
                "dataset_fingerprints": json.loads(row["dataset_fingerprints_json"]),
                "validation": json.loads(row["validation_json"]),
                "metrics": json.loads(row["metrics_json"]),
                "benchmark": json.loads(row["benchmark_json"]),
                "benchmark_comparison": json.loads(row["benchmark_comparison_json"]),
                "trades": trades,
                "equity_curve": equity,
            }

    def list_runs(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT run_id, created_at, name, strategy_name, exchange, market_type,
                       timeframe, initial_capital, final_equity, metrics_json
                FROM runs
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
            out: list[dict[str, Any]] = []
            for r in rows:
                metrics = json.loads(r["metrics_json"])
                out.append(
                    {
                        "run_id": r["run_id"],
                        "created_at": r["created_at"],
                        "name": r["name"],
                        "strategy_name": r["strategy_name"],
                        "exchange": r["exchange"],
                        "market_type": r["market_type"],
                        "timeframe": r["timeframe"],
                        "initial_capital": r["initial_capital"],
                        "final_equity": r["final_equity"],
                        "total_return": metrics.get("total_return", 0.0),
                        "sharpe_ratio": metrics.get("sharpe_ratio", 0.0),
                        "max_drawdown": metrics.get("max_drawdown", 0.0),
                        "total_trades": metrics.get("total_trades", 0),
                    }
                )
            return out

    def save_optimization(
        self,
        opt_id: str,
        strategy_name: str,
        method: str,
        metric: str,
        config_snapshot: dict[str, Any],
        trials: list[dict[str, Any]],
    ) -> str:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO optimization_runs (
                    opt_id, created_at, strategy_name, method, metric, config_json, trials_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    opt_id,
                    datetime.utcnow().isoformat(),
                    strategy_name,
                    method,
                    metric,
                    json.dumps(config_snapshot),
                    json.dumps(trials),
                ),
            )
        return opt_id
