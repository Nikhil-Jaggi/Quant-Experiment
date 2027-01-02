# Week 04 Research Tearsheet: Hierarchical Risk Parity (HRP) with Macro Volatility Regime Filter

**Baseline**: `week04_hrp_baseline` (`cov_lookback=126`, `cov_method="sample"`, `linkage_method="single"`, monthly `rebalance_every=21`, fully invested long-only $\sum w_i = 1.0$, no regime filter or drawdown brake)  
**Refined**: `week04_hrp_refined` (`cov_lookback=126`, analytical `ledoit_wolf` covariance shrinkage, `ward` hierarchical clustering linkage, `max_asset_weight=0.12`, weekly `rebalance_every=5` + `min_weight_change=0.005`, causal Macro Volatility & Correlation Regime Filter with `regime_short_vol_lookback=21` / `regime_long_vol_lookback=126` / `regime_vol_ratio_threshold=1.15` / `regime_high_corr=0.45` / `regime_high_vol=0.18` / `regime_min_exposure=0.20` + causal daily volatility crash-guard `regime_guard_drop=0.10`, causal portfolio `target_vol=8%`, and causal `-6%` drawdown circuit-breaker at `0.50x` scale)  
**Composites**: `w01_w04_mom_hrp_blend` (50/50 W01 + W04) & `all_weather_4_sleeve` (20% W01 + 40% W02 + 20% W03 + 20% W04)  
**Benchmarks**: `benchmark_buy_and_hold` (equal-weight S&P-style holding), `week01_momentum_refined`, `week02_pairs_refined`, & `week03_tsmom_refined`  
**Evaluation Setup**: 20 assets, 756 trading days (3 years, `seed=42`), strict 1-bar execution lag, 5 bps commission + 2 bps slippage.

![Week 04 Hierarchical Risk Parity Equity Curve](../../assets/week04_hrp_equity.svg)

---

## 1. Headline Results on the 3-Year Multi-Regime Stress Panel (`seed=42`)

Evaluated on `build_multi_regime_prices(seed=42)` (Bull Expansion → Rate-Hike Bear + `-9%` Flash Crash → Dispersion Recovery + V-Reversal):

| Metric | S&P Buy & Hold | Week 04 Baseline (Pure HRP) | Week 04 Refined (HRP + Regime) | W01+W04 50/50 Blend | 4-Sleeve All-Weather (20/40/20/20) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **CAGR** | -4.35% | -4.91% | **+2.91%** | **+5.19%** | **+2.72%** |
| **Annualized Volatility** | 15.39% | 14.55% | **5.08%** | **3.76%** | **2.07%** |
| **Sharpe Ratio** | -0.212 | -0.273 | **+0.590** | **+1.364** | **+1.309** |
| **Sortino Ratio** | -0.210 | -0.240 | **+0.613** | **+1.325** | **+1.204** |
| **Calmar Ratio** | -0.133 | -0.150 | **+0.415** | **+1.539** | **+0.848** |
| **Max Drawdown** | -32.66% | -32.69% | **-7.02%** | **-3.37%** | **-3.21%** |
| **Daily 95% VaR / CVaR** | -1.55% / -2.20% | -1.49% / -2.17% | **-0.46% / -0.69%** | **-0.35% / -0.48%** | **-0.19% / -0.28%** |
| **Annual Turnover** | 0.33x | 2.60x | **3.90x** | **6.55x** | **4.40x** |
| **Breakeven Total Cost** | — | — | **83.92 bps** | — | — |
| **Market Beta / Corr vs. W01** | 1.000 / — | 0.965 / +0.020 | **0.265 / -0.021** | 0.137 / — | **0.053** / — |

### Year-by-Year Regime Breakdown (`seed=42`)

| Period | S&P Buy & Hold (Max DD) | Week 04 Baseline (Sharpe / Max DD) | Week 04 Refined (Sharpe / Max DD) | 4-Sleeve All-Weather (Sharpe / Max DD) |
| :--- | ---: | ---: | ---: | ---: |
| **Year 1 — Bull Expansion** | +7.48% (-6.77%) | **+8.80%** (+1.510 / -4.26%) | **+8.57%** (+1.580 / **-3.83%**) | +2.81% (+1.613 / **-1.41%**) |
| **Year 2 — Rate-Hike Bear + Flash Crash** | -19.12% (-32.66%) | -20.98% (-1.004 / -32.69%) | **-0.64%** (-0.102 / **-6.12%**) | **+4.75%** (**+1.948** / **-1.36%**) |
| **Year 3 — Dispersion + V-Reversal** | +0.67% (-11.72%) | +0.03% (+0.064 / -11.79%) | **+1.03%** (+0.232 / **-3.96%**) | +0.65% (+0.330 / **-3.21%**) |

---

## 2. Cross-Universe Behavior & 4-Sleeve All-Weather Blend (`reports/week04_comparison.json`)

Unlike pure long/short momentum (W01) or cointegrated stat-arb (W02), HRP is a **long-only risk-allocation engine**: it preserves structural equity beta in benign markets while rotating toward cash when macro volatility and cross-asset correlations spike:

| Market Universe (`seed=42`, 20 assets, 756d, 7 bps) | Buy & Hold CAGR (Max DD) | Week 04 Baseline CAGR (Sharpe / Max DD) | Week 04 Refined CAGR (Sharpe / Max DD) | 4-Sleeve All-Weather (20/40/20/20) CAGR (Sharpe / Max DD) |
| :--- | ---: | ---: | ---: | ---: |
| **Multi-Regime Stress Panel** (bull + crash + V-rev) | -4.35% (-32.66%) | -4.91% (-0.273 / -32.69%) | **+2.91%** (**+0.590** / **-7.02%**) | **+2.72%** (**+1.309** / **-3.21%**) |
| **Standard GBM Panel** (i.i.d. random walk) | -3.73% (-26.08%) | -0.05% (+0.057 / -23.55%) | -0.31% (-0.031 / **-12.30%**) | **+0.17%** (+0.096 / **-2.61%**) |
| **Cointegrated Stat-Arb Panel** (mean-reverting spreads) | +2.52% (-18.80%) | +0.35% (+0.086 / -19.39%) | **+0.93%** (**+0.179** / **-11.31%**) | **+1.23%** (**+0.570** / **-2.25%**) |

**Key Structural Findings**:
- **Why Pure HRP Needs a Regime Filter + Daily Crash Guard**: On Year 1 Bull (`+8.80%` CAGR vs. `+7.48%` B&H), classic HRP already beat Buy & Hold on both return and drawdown (`-4.26%` vs. `-6.77%`). However, in Year 2's correlated crash (`corr=0.58`, `vol=28%`, `-9%` gap-down), 100%-invested HRP still carried `0.965` market beta and dropped `-32.69%`. Adding the Macro Volatility & Correlation Regime Filter plus `regime_guard_drop=0.10` (causal daily volatility crash-guard between weekly HRP rebalances) preserved Year 1 (`+8.57%` CAGR, `+1.580` Sharpe) while cutting Year 2's loss from `-20.98%` to **`-0.64%`** (`-6.12%` Max DD) and lifting Year 3 recovery to **`+1.03%`** (`+0.232` Sharpe).
- **Zero-Correlation Complement to Week 01 (`-0.021` corr)**: Blending 50% W01 Cross-Sectional Momentum with 50% W04 Refined HRP (`w01_w04_mom_hrp_blend`) raised Multi-Regime Sharpe from `+1.274` (W01) and `+0.590` (W04) to **`+1.364`** with **`-3.37%` Max DD**.
- **Upgrading the All-Weather Portfolio (`20% W01 + 40% W02 + 20% W03 + 20% W04`)**: Adding Week 04 HRP to the 3-sleeve All-Weather book lifted Multi-Regime CAGR (`+2.61%` → **`+2.72%`**) and Sharpe (`+1.220` → **`+1.309`**), while reducing Max Drawdown across **every single universe** (`-3.25%` → **`-3.21%`** Multi-Regime, `-3.15%` → **`-2.61%`** Standard GBM, `-2.40%` → **`-2.25%`** Cointegrated) and lowering annual turnover across all three panels (`4.40x`–`6.43x`).

---

## 3. Transaction-Cost & Slippage Sensitivity Sweep

Evaluated across `0` to `50` bps total round-trip friction (`reports/week04_refinement_report.json`):

| Total Friction (Commission + Slippage) | Multi-Regime: Baseline CAGR (Sharpe) | Multi-Regime: Refined CAGR (Sharpe) | Standard GBM: Baseline CAGR (Sharpe) | Standard GBM: Refined CAGR (Sharpe) |
| ---: | ---: | ---: | ---: | ---: |
| **0 bps** (0 + 0) | -4.73% (-0.260) | **+3.19% (+0.643)** | +0.11% (+0.070) | -0.08% (+0.013) |
| **2 bps** (2 + 0) | -4.78% (-0.264) | **+3.11% (+0.628)** | +0.06% (+0.067) | -0.14% (+0.000) |
| **5 bps** (3 + 2) | -4.86% (-0.269) | **+2.99% (+0.605)** | -0.01% (+0.061) | -0.24% (-0.019) |
| **7 bps** (5 + 2, Standard) | -4.91% (-0.273) | **+2.91% (+0.590)** | -0.05% (+0.057) | -0.31% (-0.031) |
| **15 bps** (10 + 5) | -5.10% (-0.287) | **+2.59% (+0.528)** | -0.23% (+0.043) | -0.58% (-0.081) |
| **25 bps** (15 + 10) | -5.35% (-0.305) | **+2.19% (+0.452)** | -0.46% (+0.024) | -0.91% (-0.144) |
| **50 bps** (30 + 20) | -5.96% (-0.349) | **+1.20% (+0.260)** | -1.02% (-0.022) | -1.74% (-0.300) |

With `3.90x` annual turnover (`min_weight_change=0.005` trade buffering), Week 04 Refined stays profitable up to **`83.92 bps`** round-trip friction on the Multi-Regime Stress panel (`+1.20%` CAGR even at 50 bps).

---

## 4. Walk-Forward OOS, Parameter Stability, & 6-Seed Monte Carlo

- **Walk-Forward Out-of-Sample Validation** (Multi-Regime Panel, 5 expanding folds, `initial_train_bars=252`, `test_bars=100`, `warmup_bars=130`):
  - Aggregate OOS CAGR: **+1.96%**, OOS Sharpe: **+0.311**, OOS Max DD: **-6.26%**, OOS Turnover: **4.86x**.
  - Folds covering Bull/Recovery regimes delivered strong OOS risk-adjusted gains (Fold 1: `+0.232` Sharpe; Fold 4: **`+1.089`** Sharpe; Fold 5: **`+1.072`** Sharpe), while Fold 2–3 bear crash exposure remained tightly bounded (`-2.67%` and `-5.93%` Max DD).
- **Parameter Stability Grid (`linkage_method in {"single", "ward"}`, `regime_high_corr in {0.40, 0.45, 0.50}`, post-126d slice)**:
  - **6 / 6 configurations profitable**: CAGR ranged from **+2.98% to +4.23%**, Sharpe from **+0.569 to +0.719**, Max DD from **-6.36% to -7.09%**, and turnover from **4.04x to 4.90x**.
  - `ward` linkage outperformed `single` linkage at every correlation threshold (`+0.719` vs. `+0.603` at `0.40`, `+0.646` vs. `+0.579` at `0.45`, `+0.647` vs. `+0.569` at `0.50`), confirming that Ward clustering avoids single-linkage chaining.
- **6-Seed Monte Carlo Robustness (`seeds = [7, 19, 42, 99, 123, 2026]`)**:
  - **Multi-Regime Stress (6-seed mean)**: Baseline `-8.57%` CAGR (`-0.561` Sharpe, `-39.13%` Max DD, `2.61x` turn) → Refined **+0.96% CAGR** (**+0.210** Sharpe, **-10.55%** Max DD, `3.54x` turnover) — cutting mean crash drawdown by **73%**.
  - **Standard GBM (6-seed mean)**: Baseline `+3.12%` CAGR (`+0.277` Sharpe, `-18.97%` Max DD, `2.23x` turn) → Refined **+0.65% CAGR** (**+0.098** Sharpe, **-10.72%** Max DD, `3.79x` turnover) — trading raw bull beta for a **43%** reduction in Max DD while staying positive on average.

---

## 5. Key Takeaways & Transition to Week 05

1. **OR Clustering + Shrinkage Stabilizes Weights**: Ledoit-Wolf shrinkage and Ward linkage eliminate rank-deficiency noise and single-linkage chaining, keeping annual turnover under `3.9x` even with weekly regime checks.
2. **Macro Volatility Regime Filtering Protects Long-Only Portfolios**: Pure HRP cannot escape systematic equity crashes because long-only weights always sum to 1.0; scaling exposure dynamically via short/long macro volatility ratios and cross-asset correlation limits crisis drawdowns from `-39.1%` to `-10.6%` across 6 seeds.
3. **Next (Week 05)**: Dynamic Hedge-Ratio Mean Reversion (Kalman Filter) to upgrade statistical arbitrage from static rolling OLS hedge ratios to online state-space tracking.
