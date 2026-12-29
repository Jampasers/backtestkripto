# Performance Metrics & Mathematical Definitions

All metrics are computed in `backtestkripto.analytics.metrics.compute_performance_metrics`.

## Annualization & Risk-Free Rate Assumptions

- **Crypto 24/7/365 Convention**: `periods_per_year = (365 * 86400) / timeframe_seconds` (e.g., `8,760` for `1h`, `365` for `1d`).
- **Risk-Free Rate**: Configurable via `backtest.risk_free_rate` (annualized, default `0.0`), converted per bar as `rf_bar = (1 + rf)^(1 / periods_per_year) - 1`.

## Metric Formulas

- **Total Return**: $(E_{\text{final}} - E_0) / E_0$.
- **CAGR**: $(E_{\text{final}} / E_0)^{1 / Y} - 1$, where $Y$ is elapsed calendar years.
- **Volatility**: $\text{std}(r_t, \text{ddof}=1) \cdot \sqrt{N_{\text{ppy}}}$.
- **Sharpe Ratio**: $\frac{\text{mean}(r_t - r_{f,\text{bar}})}{\text{std}(r_t, \text{ddof}=1)} \cdot \sqrt{N_{\text{ppy}}}$.
- **Sortino Ratio**: $\frac{\text{mean}(r_t - r_{f,\text{bar}})}{\sqrt{\text{mean}(\min(0, r_t - r_{f,\text{bar}})^2)}} \cdot \sqrt{N_{\text{ppy}}}$.
- **Max Drawdown**: $\max_t \frac{\max_{s \le t} E_s - E_t}{\max_{s \le t} E_s}$.
- **Max Drawdown Duration**: Longest peak-to-recovery (or peak-to-end) span in hours.
- **Calmar Ratio**: $\text{CAGR} / \text{MaxDrawdown}$.
- **Recovery Factor**: $\text{NetProfit} / \text{MaxDrawdownAbs}$.
- **VaR (95%)**: 5th percentile of bar-to-bar simple returns.
- **CVaR (95%)**: Mean of returns at or below VaR (95%).
- **Profit Factor**: $\text{GrossProfit} / |\text{GrossLoss}|$.
- **Expectancy**: $P(\text{win}) \cdot \overline{\text{Win}} + P(\text{loss}) \cdot \overline{\text{Loss}}$.
- **R-Multiple**: $\text{NetPnL} / (|\text{EntryPrice} - \text{InitialStopLoss}| \cdot \text{Quantity})$ when an initial stop-loss is set.
