# QuantForge Strategy Leaderboard

Standardized comparison across all weekly strategies evaluated on reproducible 3-year multi-asset panels (`seed=42`, 20 assets, 756 trading days, 5 bps commission + 2 bps slippage).

## 1. Multi-Regime Stress Benchmark (`seed=42`, Bull + Bear Crash + V-Reversal)

| Week | Strategy | Status | CAGR | Ann. Vol | Sharpe | Sortino | Max DD | 95% CVaR | Ann. Turnover | Beta vs. B&H |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| — | **S&P-Style Buy & Hold (Benchmark)** | Reference | -4.35% | 15.39% | -0.212 | -0.210 | -32.66% | -2.20% | 0.33x | 1.000 |
| 01 | **Cross-Sectional Momentum (Baseline)** | Baseline | +4.58% | 5.21% | +0.882 | +0.807 | -4.42% | -0.71% | 33.33x | -0.008 |
| 01 | **Cross-Sectional Momentum (Refined)** | Completed | **+7.30%** | 5.65% | +1.274 | +1.191 | -5.27% | -0.76% | 10.16x | +0.008 |
| 02 | **Cointegrated Pairs (Refined)** | Cross-Test | -0.39% | **1.83%** | -0.206 | -0.134 | -5.55% | **-0.29%** | **2.77x** | +0.021 |
| 03 | **Time-Series Momentum (Baseline)** | Baseline | -1.94% | 5.09% | -0.359 | -0.325 | -10.57% | -0.79% | 16.04x | -0.099 |
| 03 | **Time-Series Momentum (Refined)** | Completed | +3.85% | 4.51% | +0.860 | +0.794 | -5.63% | -0.68% | 5.48x | -0.051 |
| 04 | **HRP (Baseline, Pure Long-Only)** | Baseline | -4.91% | 14.55% | -0.273 | -0.240 | -32.69% | -2.17% | **2.60x** | +0.965 |
| 04 | **HRP + Macro Vol Regime Filter (Refined)** | Completed | +2.91% | 5.08% | +0.590 | +0.613 | -7.02% | -0.69% | 3.90x | +0.265 |
| 01+03 | **Momentum Duo (50/50 W01+W03)** | Composite | +5.65% | 3.94% | **+1.416** | **+1.321** | -3.58% | -0.53% | 7.33x | -0.021 |
| 01+04 | **Momentum + HRP (50/50 W01+W04)** | Composite | +5.19% | 3.76% | +1.364 | +1.325 | -3.37% | -0.48% | 6.55x | +0.137 |
| 01+02+03 | **All-Weather 3-Sleeve (25/50/25)** | Composite | +2.61% | 2.13% | +1.220 | +1.104 | -3.25% | -0.30% | 5.04x | **0.000** |
| 01..04 | **All-Weather 4-Sleeve (20/40/20/20)** | Composite | +2.72% | **2.07%** | +1.309 | +1.204 | **-3.21%** | **-0.28%** | 4.40x | +0.053 |

## 2. Standard Correlated GBM Benchmark (`seed=42`)

| Week | Strategy | Status | CAGR | Ann. Vol | Sharpe | Sortino | Max DD | 95% CVaR | Ann. Turnover | Beta vs. B&H |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| — | **S&P-Style Buy & Hold (Benchmark)** | Reference | -3.73% | 13.95% | -0.203 | -0.206 | -26.08% | -1.75% | 0.33x | 1.000 |
| 01 | **Cross-Sectional Momentum (Baseline)** | Baseline | +0.04% | 5.28% | +0.034 | +0.029 | -8.42% | -0.77% | 32.60x | -0.011 |
| 01 | **Cross-Sectional Momentum (Refined)** | Completed | **+2.44%** | 5.67% | **+0.453** | **+0.419** | -6.34% | -0.78% | 10.12x | -0.044 |
| 02 | **Cointegrated Pairs (Baseline)** | Baseline | -1.30% | 4.19% | -0.292 | -0.247 | -9.54% | -0.68% | 13.93x | +0.015 |
| 02 | **Cointegrated Pairs (Refined)** | Completed | -0.05% | **1.94%** | -0.016 | -0.011 | -4.90% | -0.31% | 3.29x | **-0.008** |
| 03 | **Time-Series Momentum (Baseline)** | Baseline | -0.73% | 4.55% | -0.137 | -0.123 | -6.33% | -0.66% | 12.02x | -0.085 |
| 03 | **Time-Series Momentum (Refined)** | Completed | -1.64% | 3.55% | -0.448 | -0.379 | -6.15% | -0.58% | 4.46x | -0.023 |
| 04 | **HRP (Baseline, Pure Long-Only)** | Baseline | -0.05% | 12.33% | +0.057 | +0.053 | -23.55% | -1.65% | **2.26x** | +0.954 |
| 04 | **HRP + Macro Vol Regime Filter (Refined)** | Completed | -0.31% | 5.37% | -0.031 | -0.028 | -12.30% | -0.81% | 3.36x | +0.381 |
| 01+02 | **Orthogonal Blend (50/50 W01+W02)** | Composite | +1.23% | 2.94% | +0.432 | +0.405 | -3.99% | -0.38% | 6.69x | -0.016 |
| 01+03 | **Momentum Duo (50/50 W01+W03)** | Composite | +0.45% | 3.69% | +0.140 | +0.127 | -4.59% | -0.54% | 6.89x | -0.034 |
| 01+04 | **Momentum + HRP (50/50 W01+W04)** | Composite | +1.17% | 3.73% | +0.330 | +0.296 | -4.07% | -0.52% | 6.31x | +0.169 |
| 01+02+03 | **All-Weather 3-Sleeve (25/50/25)** | Composite | +0.22% | 2.01% | +0.122 | +0.112 | -3.15% | **-0.28%** | 5.07x | -0.020 |
| 01..04 | **All-Weather 4-Sleeve (20/40/20/20)** | Composite | +0.17% | **1.93%** | +0.096 | +0.086 | **-2.61%** | **-0.28%** | 4.40x | +0.060 |

## 3. Cointegrated Stat-Arb Panel (`seed=42`, 6 Cointegrated Pairs + 8 Decoys)

Because pure GBM contains zero true cointegration, statistical arbitrage and cross-strategy blends are also evaluated on `generate_cointegrated_market(seed=42)`:

| Week | Strategy | Status | CAGR | Ann. Vol | Sharpe | Sortino | Max DD | 95% CVaR | Ann. Turnover | Beta vs. B&H |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| — | **S&P-Style Buy & Hold (Benchmark)** | Reference | +2.52% | 12.93% | +0.257 | +0.257 | -18.80% | -1.72% | 0.33x | 1.000 |
| 01 | **Cross-Sectional Momentum (Refined)** | Cross-Test | -3.19% | 3.76% | -0.843 | -0.714 | -9.68% | -0.61% | 5.99x | +0.007 |
| 02 | **Cointegrated Pairs (Baseline)** | Baseline | +2.64% | 4.20% | +0.641 | +0.636 | -4.97% | -0.58% | 14.67x | -0.011 |
| 02 | **Cointegrated Pairs (Refined)** | Completed | **+4.74%** | 2.72% | **+1.719** | **+1.405** | -3.39% | -0.38% | 10.10x | **+0.002** |
| 03 | **Time-Series Momentum (Baseline)** | Baseline | -2.47% | 5.04% | -0.471 | -0.424 | -9.42% | -0.75% | 13.29x | +0.034 |
| 03 | **Time-Series Momentum (Refined)** | Cross-Test | -1.33% | 3.56% | -0.360 | -0.307 | -6.78% | -0.58% | 4.63x | +0.092 |
| 04 | **HRP (Baseline, Pure Long-Only)** | Baseline | +0.35% | 10.41% | +0.086 | +0.078 | -19.39% | -1.46% | **2.30x** | +0.838 |
| 04 | **HRP + Macro Vol Regime Filter (Refined)** | Cross-Test | +0.93% | 6.27% | +0.179 | +0.164 | -11.31% | -0.96% | 4.21x | +0.432 |
| 01+02 | **Orthogonal Blend (50/50 W01+W02)** | Composite | +0.73% | 2.37% | +0.319 | +0.280 | -3.10% | -0.35% | 8.00x | +0.004 |
| 01+02+03 | **All-Weather 3-Sleeve (25/50/25)** | Composite | +1.23% | **1.98%** | +0.625 | +0.561 | -2.40% | **-0.28%** | 7.49x | +0.025 |
| 01..04 | **All-Weather 4-Sleeve (20/40/20/20)** | Composite | +1.23% | 2.18% | +0.570 | +0.513 | **-2.25%** | -0.33% | 6.43x | +0.107 |

*Generated via `python scripts/run_week01_benchmark.py` (`reports/week01_comparison.json`), `python scripts/run_week02_benchmark.py` (`reports/week02_comparison.json`), `python scripts/run_week03_benchmark.py` (`reports/week03_comparison.json`), and `python scripts/run_week04_benchmark.py` (`reports/week04_comparison.json`). See [Week 01 Research Tearsheet](docs/strategies/week01_momentum_findings.md), [Week 02 Research Tearsheet](docs/strategies/week02_pairs_findings.md), [Week 03 Research Tearsheet](docs/strategies/week03_tsmom_findings.md), and [Week 04 Research Tearsheet](docs/strategies/week04_hrp_findings.md).*
