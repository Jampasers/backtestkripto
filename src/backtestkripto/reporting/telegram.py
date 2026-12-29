"""Telegram Bot API notifier for sending backtest summaries and report files."""

from __future__ import annotations

import html
import os
import time
from pathlib import Path
from typing import Any

import requests

from backtestkripto.config.schema import TelegramNotificationConfig
from backtestkripto.core.exceptions import BacktestKriptoError, ConfigurationError
from backtestkripto.utils.logging import get_logger

logger = get_logger("reporting.telegram")

TELEGRAM_API_BASE = "https://api.telegram.org"


def format_telegram_summary(run_data: dict[str, Any]) -> str:
    """Format a backtest result dictionary into a clean Telegram HTML summary message."""
    metrics = run_data.get("metrics", {})
    name = html.escape(str(run_data.get("name", "Backtest Run")))
    run_id = html.escape(str(run_data.get("run_id", "")))
    strategy = html.escape(str(run_data.get("strategy_name", "")))
    exchange = html.escape(str(run_data.get("exchange", "")))
    market_type = html.escape(str(run_data.get("market_type", "")))
    symbols = ", ".join(str(s) for s in run_data.get("symbols", []))
    symbols_esc = html.escape(symbols)
    timeframe = html.escape(str(run_data.get("timeframe", "")))

    init_cap = float(run_data.get("initial_capital", 0.0))
    final_eq = float(metrics.get("final_equity", init_cap))
    total_ret = float(metrics.get("total_return", 0.0)) * 100.0
    cagr = float(metrics.get("cagr", 0.0)) * 100.0
    sharpe = float(metrics.get("sharpe_ratio", 0.0))
    sortino = float(metrics.get("sortino_ratio", 0.0))
    max_dd = float(metrics.get("max_drawdown", 0.0)) * 100.0
    win_rate = float(metrics.get("win_rate", 0.0)) * 100.0
    pf = float(metrics.get("profit_factor", 0.0))
    total_trades = int(metrics.get("total_trades", 0))
    commission = float(metrics.get("total_commission", 0.0))

    validation = run_data.get("validation", {})
    warn_count = sum(len(rep.get("warnings", [])) for rep in validation.values())
    err_count = sum(len(rep.get("errors", [])) for rep in validation.values())

    lines = [
        f"<b>Backtest Report: {name}</b>",
        f"<code>{run_id}</code>",
        "",
        f"<b>Strategy:</b> {strategy}",
        f"<b>Market:</b> {exchange} ({market_type}) | {symbols_esc} [{timeframe}]",
        f"<b>Capital:</b> {init_cap:,.2f} -> {final_eq:,.2f}",
        "",
        f"<b>Total Return:</b> {total_ret:+.2f}%",
        f"<b>CAGR:</b> {cagr:+.2f}%",
        f"<b>Sharpe / Sortino:</b> {sharpe:.2f} / {sortino:.2f}",
        f"<b>Max Drawdown:</b> {max_dd:.2f}%",
        f"<b>Win Rate:</b> {win_rate:.2f}% ({total_trades} trades)",
        f"<b>Profit Factor:</b> {pf:.2f}",
        f"<b>Commission Paid:</b> {commission:,.2f}",
    ]

    if warn_count > 0 or err_count > 0:
        lines.append("")
        lines.append(f"<b>Data Integrity:</b> {warn_count} warning(s), {err_count} error(s)")

    return "\n".join(lines)


class TelegramNotifier:
    """Sends backtest summaries and report files via the Telegram Bot API.

    Credentials are read from environment variables by default (never hardcoded).
    """

    def __init__(
        self,
        config: TelegramNotificationConfig | None = None,
        *,
        bot_token: str | None = None,
        chat_id: str | None = None,
    ) -> None:
        self.config = config or TelegramNotificationConfig()
        self.bot_token = bot_token or os.environ.get(self.config.bot_token_env, "").strip()
        self.chat_id = (
            chat_id
            or self.config.chat_id
            or os.environ.get(self.config.chat_id_env, "").strip()
        )

    def _validate_credentials(self) -> None:
        if not self.bot_token:
            raise ConfigurationError(
                f"Telegram bot token missing. Set environment variable '{self.config.bot_token_env}'."
            )
        if not self.chat_id:
            raise ConfigurationError(
                f"Telegram chat_id missing. Set 'notifications.telegram.chat_id' or "
                f"environment variable '{self.config.chat_id_env}'."
            )

    def _post_with_retry(
        self,
        endpoint: str,
        *,
        data: dict[str, Any],
        files: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        self._validate_credentials()
        url = f"{TELEGRAM_API_BASE}/bot{self.bot_token}/{endpoint}"
        last_error: Exception | None = None

        for attempt in range(self.config.max_retries):
            try:
                resp = requests.post(
                    url,
                    data=data,
                    files=files,
                    timeout=self.config.timeout_seconds,
                )
                if resp.status_code == 429:
                    retry_after = float(resp.json().get("parameters", {}).get("retry_after", 2.0))
                    time.sleep(min(retry_after, 10.0))
                    continue
                resp.raise_for_status()
                payload: dict[str, Any] = resp.json()
                if not payload.get("ok", False):
                    raise BacktestKriptoError(
                        f"Telegram API returned error: {payload.get('description', 'unknown error')}"
                    )
                return payload
            except Exception as exc:
                last_error = exc
                if attempt + 1 < self.config.max_retries:
                    backoff = 1.0 * (2**attempt)
                    logger.warning(
                        "Telegram '%s' failed (%s) on attempt %d/%d; retrying in %.1fs",
                        endpoint,
                        exc,
                        attempt + 1,
                        self.config.max_retries,
                        backoff,
                    )
                    time.sleep(backoff)

        raise BacktestKriptoError(
            f"Telegram '{endpoint}' failed after {self.config.max_retries} attempts: {last_error}"
        ) from last_error

    def send_message(self, text: str, *, parse_mode: str = "HTML") -> dict[str, Any]:
        """Send a text message to the configured Telegram chat."""
        return self._post_with_retry(
            "sendMessage",
            data={
                "chat_id": self.chat_id,
                "text": text,
                "parse_mode": parse_mode,
                "disable_web_page_preview": "true",
            },
        )

    def send_document(
        self,
        file_path: str | Path,
        *,
        caption: str | None = None,
    ) -> dict[str, Any]:
        """Upload and send a report file (HTML, JSON, CSV) to Telegram."""
        path = Path(file_path)
        if not path.exists():
            raise BacktestKriptoError(f"Report file not found for Telegram upload: {path}")

        data: dict[str, Any] = {"chat_id": self.chat_id}
        if caption:
            data["caption"] = caption[:1024]

        with path.open("rb") as fh:
            return self._post_with_retry(
                "sendDocument",
                data=data,
                files={"document": (path.name, fh)},
            )

    def send_backtest_report(
        self,
        run_data: dict[str, Any],
        report_files: dict[str, Path] | None = None,
    ) -> dict[str, Any]:
        """Send formatted backtest summary and optional HTML/JSON report attachments."""
        responses: dict[str, Any] = {}
        if self.config.send_summary:
            summary = format_telegram_summary(run_data)
            responses["summary"] = self.send_message(summary, parse_mode="HTML")

        files = report_files or {}
        run_id = run_data.get("run_id", "")
        if self.config.send_html_report and "html" in files:
            responses["html_document"] = self.send_document(
                files["html"],
                caption=f"Interactive HTML report ({run_id})",
            )
        if self.config.send_json_report and "json" in files:
            responses["json_document"] = self.send_document(
                files["json"],
                caption=f"JSON report ({run_id})",
            )
        return responses
