"""Unit and CLI integration tests for Telegram report notifications."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
import yaml
from typer.testing import CliRunner

from backtestkripto.cli.main import app
from backtestkripto.config.schema import TelegramNotificationConfig
from backtestkripto.core.exceptions import ConfigurationError
from backtestkripto.data.synthetic import generate_synthetic_ohlcv
from backtestkripto.reporting.telegram import TelegramNotifier, format_telegram_summary

runner = CliRunner()


def _sample_run_data() -> dict[str, Any]:
    return {
        "run_id": "run_test_tg_001",
        "name": "BTC <EMA> & Strategy",
        "strategy_name": "ema_crossover",
        "exchange": "binance",
        "market_type": "spot",
        "symbols": ["BTC/USDT"],
        "timeframe": "1h",
        "initial_capital": 10000.0,
        "metrics": {
            "final_equity": 11250.5,
            "total_return": 0.12505,
            "cagr": 0.25,
            "sharpe_ratio": 1.85,
            "sortino_ratio": 2.40,
            "max_drawdown": 0.082,
            "win_rate": 0.55,
            "profit_factor": 1.72,
            "total_trades": 20,
            "total_commission": 42.15,
        },
        "validation": {"BTC/USDT": {"warnings": ["1 gap"], "errors": []}},
    }


def test_format_telegram_summary_escapes_html_and_includes_metrics() -> None:
    msg = format_telegram_summary(_sample_run_data())
    assert "BTC &lt;EMA&gt; &amp; Strategy" in msg
    assert "run_test_tg_001" in msg
    assert "+12.50%" in msg
    assert "1.85 / 2.40" in msg
    assert "1 warning(s), 0 error(s)" in msg


def test_missing_telegram_credentials_raises_configuration_error(monkeypatch) -> None:
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.delenv("TELEGRAM_CHAT_ID", raising=False)
    notifier = TelegramNotifier(TelegramNotificationConfig(enabled=True))
    with pytest.raises(ConfigurationError, match="TELEGRAM_BOT_TOKEN"):
        notifier.send_message("hello")


def test_send_backtest_report_with_retry_and_document_upload(tmp_path: Path) -> None:
    html_file = tmp_path / "report.html"
    html_file.write_text("<html><body>ok</body></html>", encoding="utf-8")

    ok_resp = MagicMock()
    ok_resp.status_code = 200
    ok_resp.json.return_value = {"ok": True, "result": {"message_id": 123}}
    ok_resp.raise_for_status.return_value = None

    fail_resp = MagicMock()
    fail_resp.status_code = 500
    fail_resp.raise_for_status.side_effect = RuntimeError("temporary 500")

    cfg = TelegramNotificationConfig(
        enabled=True,
        send_summary=True,
        send_html_report=True,
        max_retries=2,
    )
    notifier = TelegramNotifier(cfg, bot_token="123:FAKE_TOKEN", chat_id="-100999")

    with (
        patch("backtestkripto.reporting.telegram.time.sleep", return_value=None),
        patch(
            "backtestkripto.reporting.telegram.requests.post",
            side_effect=[fail_resp, ok_resp, ok_resp],
        ) as mock_post,
    ):
        responses = notifier.send_backtest_report(_sample_run_data(), {"html": html_file})

    assert "summary" in responses
    assert "html_document" in responses
    assert mock_post.call_count == 3
    assert "sendMessage" in mock_post.call_args_list[0].args[0]
    assert "sendDocument" in mock_post.call_args_list[2].args[0]


def test_cli_run_and_notify_telegram(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "123:TEST_TOKEN")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "999999")

    csv_path = tmp_path / "btc.csv"
    generate_synthetic_ohlcv(n_bars=120, timeframe="1h", seed=42).to_csv(csv_path, index=False)
    cfg_path = tmp_path / "tg_cfg.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "backtest": {
                    "name": "TG CLI Test",
                    "exchange": "binance",
                    "market_type": "spot",
                    "symbol": "BTC/USDT",
                    "timeframe": "1h",
                    "start_date": "2024-01-01",
                    "end_date": "2024-02-01",
                    "initial_capital": 10000,
                    "db_path": str(tmp_path / "tg.db"),
                    "data_files": {"BTC/USDT": str(csv_path)},
                },
                "strategy": {"name": "ema_crossover", "parameters": {"fast_period": 5, "slow_period": 12}},
            }
        ),
        encoding="utf-8",
    )

    ok_resp = MagicMock()
    ok_resp.status_code = 200
    ok_resp.json.return_value = {"ok": True, "result": {"message_id": 1}}
    ok_resp.raise_for_status.return_value = None

    with patch("backtestkripto.reporting.telegram.requests.post", return_value=ok_resp) as mock_post:
        res_run = runner.invoke(
            app,
            [
                "run",
                "--config",
                str(cfg_path),
                "--report-dir",
                str(tmp_path / "reports"),
                "--notify-telegram",
            ],
        )
        assert res_run.exit_code == 0
        assert "Telegram notification sent successfully" in res_run.stdout

        res_test = runner.invoke(app, ["notify", "telegram-test"])
        assert res_test.exit_code == 0
        assert "Telegram test message delivered" in res_test.stdout
        assert mock_post.call_count >= 3
