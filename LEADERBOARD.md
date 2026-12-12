# QuantForge Strategy Leaderboard

Standardized comparison across all weekly strategies evaluated on the reproducible 3-year multi-asset benchmark (`seed=42`, 20 assets, 756 trading days, 5 bps commission + 2 bps slippage).

| Week | Strategy | Status | CAGR | Ann. Vol | Sharpe | Sortino | Max DD | 95% CVaR | Ann. Turnover | Beta vs. B&H |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| — | **S&P-Style Buy & Hold (Benchmark)** | Reference | -3.73% | 13.95% | -0.203 | -0.206 | -26.08% | -1.75% | 0.33x | 1.000 |
| 01 | **Cross-Sectional Momentum (Baseline)** | In Progress | +0.04% | 5.28% | +0.034 | +0.029 | -8.42% | -0.77% | 32.60x | -0.011 |

*Generated via `python scripts/run_week01_benchmark.py` (`reports/week01_comparison.json`). See [Week 01 Research Findings](docs/strategies/week01_momentum_findings.md) for detailed analysis.*
