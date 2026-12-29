# Configuration Reference

Backtests are driven by validated YAML or JSON files parsed into `backtestkripto.config.AppConfig`. Invalid fields or cross-field violations (e.g., `leverage > 1` on `spot`, or `end_date <= start_date`) fail fast before execution.

## Example Configuration (`configs/btc_ema.yaml`)

```yaml
backtest:
  name: "BTC EMA Strategy"
  exchange: "binance"
  market_type: "spot"          # spot | futures | perpetual
  symbol: "BTC/USDT"           # or use symbols: ["BTC/USDT", "ETH/USDT"]
  timeframe: "1h"              # 1m, 5m, 15m, 1h, 4h, 1d, 1w
  higher_timeframes: []        # optional e.g. ["4h", "1d"]
  start_date: "2024-01-01"
  end_date: "2025-01-01"
  initial_capital: 10000
  quote_currency: "USDT"
  data_dir: "data/cache"
  data_files: {}               # optional {"BTC/USDT": "/path/to/local.csv"}
  seed: 42
  db_path: "backtest_results.db"
  strict_data_validation: false

execution:
  fee_rate: 0.001
  maker_fee: 0.001
  taker_fee: 0.001
  fee_preset: null             # binance_spot | binance_futures | bybit_spot | bybit_futures | okx_spot | okx_futures
  slippage_model: "percentage" # fixed | percentage | volume | market_impact
  slippage_bps: 5
  max_volume_participation: 0.10
  allow_partial_fills: true
  collision_policy: "conservative" # conservative | optimistic | open_proximity
  fill_on_next_open: true
  allow_same_bar_close_fill: false
  margin_mode: "cash"          # cash | isolated | cross
  leverage: 1.0
  maintenance_margin_rate: 0.005
  default_funding_rate: 0.0
  funding_interval_hours: 8

risk:
  sizing_method: "risk_based"  # fixed_quantity | fixed_equity_pct | fixed_fractional | risk_based | atr_based | volatility_adjusted
  max_risk_per_trade: 0.01
  max_daily_loss: 0.05
  max_drawdown: 0.20
  max_open_positions: 3
  max_portfolio_exposure: 1.0
  max_correlated_exposure: 1.0
  max_leverage: 1.0
  max_consecutive_losses: 10

strategy:
  name: "ema_crossover"
  mode: "long_only"            # long_only | short_only | long_short
  parameters:
    fast_period: 20
    slow_period: 50
    stop_loss_atr: 2.0
    take_profit_atr: 3.0

notifications:
  telegram:
    enabled: false
    bot_token_env: "TELEGRAM_BOT_TOKEN"
    chat_id_env: "TELEGRAM_CHAT_ID"
    send_summary: true
    send_html_report: true
    send_json_report: false
```
