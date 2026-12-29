"""Reporting, interactive Plotly visualizations, and Telegram notifications."""

from backtestkripto.reporting.charts import (
    build_candlestick_trades_chart,
    build_equity_and_drawdown_chart,
    build_exposure_chart,
    build_monthly_returns_chart,
    build_strategy_comparison_chart,
)
from backtestkripto.reporting.exporter import export_report_bundle, result_to_serializable_dict
from backtestkripto.reporting.telegram import TelegramNotifier, format_telegram_summary

__all__ = [
    "TelegramNotifier",
    "build_candlestick_trades_chart",
    "build_equity_and_drawdown_chart",
    "build_exposure_chart",
    "build_monthly_returns_chart",
    "build_strategy_comparison_chart",
    "export_report_bundle",
    "format_telegram_summary",
    "result_to_serializable_dict",
]
