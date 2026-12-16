# QuantForge Strategy Leaderboard

Standardized comparison across all weekly strategies evaluated on the reproducible 3-year multi-asset benchmark (`seed=42`, 20 assets, 756 trading days, 5 bps commission + 2 bps slippage).

## 1. Standard Correlated GBM Benchmark (`seed=42`)

| Week | Strategy | Status | CAGR | Ann. Vol | Sharpe | Sortino | Max DD | 95% CVaR | Ann. Turnover | Beta vs. B&H |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| — | **S&P-Style Buy & Hold (Benchmark)** | Reference | -3.73% | 13.95% | -0.203 | -0.206 | -26.08% | -1.75% | 0.33x | 1.000 |
| 01 | **Cross-Sectional Momentum (Baseline)** | Baseline | +0.04% | 5.28% | +0.034 | +0.029 | -8.42% | -0.77% | 32.60x | -0.011 |
| 01 | **Cross-Sectional Momentum (Refined)** | Completed | **+2.44%** | 5.67% | +0.453 | **+0.419** | -6.34% | -0.78% | 10.12x | -0.044 |
| 02 | **Cointegrated Pairs (Baseline)** | Baseline | -1.30% | 4.19% | -0.292 | -0.247 | -9.54% | -0.68% | 13.93x | +0.015 |
| 02 | **Cointegrated Pairs (Refined)** | Completed | -0.05% | **1.94%** | -0.016 | -0.011 | **-4.90%** | **-0.31%** | **3.29x** | **-0.008** |
| 01+02 | **Orthogonal Blend (50/50 W01+W02)** | Composite | +1.23% | 2.94% | +0.432 | +0.405 | **-3.99%** | **-0.38%** | 6.69x | -0.016 |

## 2. Cointegrated Stat-Arb Panel (`seed=42`, 6 Cointegrated Pairs + 8 Decoys)

Because pure GBM contains zero true cointegration, statistical arbitrage strategies are also evaluated on the reproducible cointegrated multi-asset panel (`generate_cointegrated_market(seed=42)`):

| Week | Strategy | Status | CAGR | Ann. Vol | Sharpe | Sortino | Max DD | 95% CVaR | Ann. Turnover | Beta vs. B&H |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| — | **S&P-Style Buy & Hold (Benchmark)** | Reference | +2.52% | 12.93% | +0.257 | +0.257 | -18.80% | -1.72% | 0.33x | 1.000 |
| 01 | **Cross-Sectional Momentum (Refined)** | Cross-Test | -3.19% | 3.76% | -0.843 | -0.714 | -9.68% | -0.61% | 5.99x | +0.007 |
| 02 | **Cointegrated Pairs (Baseline)** | Baseline | +2.64% | 4.20% | +0.641 | +0.636 | -4.97% | -0.58% | 14.67x | -0.011 |
| 02 | **Cointegrated Pairs (Refined)** | Completed | **+4.74%** | **2.72%** | **+1.719** | **+1.405** | **-3.39%** | **-0.38%** | **10.10x** | **+0.002** |
| 01+02 | **Orthogonal Blend (50/50 W01+W02)** | Composite | +0.73% | **2.37%** | +0.319 | +0.280 | **-3.10%** | **-0.35%** | 8.00x | +0.004 |

*Generated via `python scripts/run_week01_benchmark.py` (`reports/week01_comparison.json`) and `python scripts/run_week02_benchmark.py` (`reports/week02_comparison.json`). See [Week 01 Research Tearsheet](docs/strategies/week01_momentum_findings.md) and [Week 02 Research Tearsheet](docs/strategies/week02_pairs_findings.md).*
