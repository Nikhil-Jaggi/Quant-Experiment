# Week 03 Research Tearsheet: Time-Series Momentum (Volatility-Targeted Trend Following)

**Baseline**: `week03_tsmom_baseline` (`lookback_days=126`, `vol_lookback=60` rolling realized vol, `asset_vol_target=15%`, daily `rebalance_every=1` binary sign sizing, `max_leverage=1.5`, no portfolio vol targeting or drawdown brake)  
**Refined**: `week03_tsmom_refined` (multi-horizon ensemble `lookback_days=(42, 84, 126)` with weights `(0.30, 0.35, 0.35)`, `skip_days=1`, `vol_lookback=40` EWMA volatility, continuous vol-normalized trend signal `tanh(z / 1.0)`, hysteresis deadband `entry_threshold=0.25` / `exit_threshold=0.10`, weekly `rebalance_every=5` + `min_weight_change=0.01` buffer, causal portfolio `target_vol=8%` over `21` days, causal `-6%` drawdown circuit-breaker at `0.50x` scale)  
**Composites**: `w01_w03_momentum_blend` (50/50 W01 + W03) & `all_weather_w01_w02_w03` (25% W01 + 50% W02 + 25% W03)  
**Benchmarks**: `benchmark_buy_and_hold` (equal-weight S&P-style holding), `week01_momentum_refined`, & `week02_pairs_refined`  
**Evaluation Setup**: 20 assets, 756 trading days (3 years, `seed=42`), strict 1-bar execution lag, 5 bps commission + 2 bps slippage.

![Week 03 Time-Series Momentum Equity Curve](../../assets/week03_tsmom_equity.svg)

---

## 1. Headline Results on the 3-Year Multi-Regime Stress Panel (`seed=42`)

Evaluated on `build_multi_regime_prices(seed=42)` (Bull Expansion → Rate-Hike Bear + `-9%` Flash Crash → Dispersion Recovery + V-Reversal):

| Metric | S&P Buy & Hold | Week 01 Refined | Week 03 Baseline | Week 03 Refined | W01+W03 50/50 Blend |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **CAGR** | -4.35% | +7.30% | -1.94% | **+3.85%** | **+5.65%** |
| **Annualized Volatility** | 15.39% | 5.65% | 5.09% | **4.51%** | **3.94%** |
| **Sharpe Ratio** | -0.212 | +1.274 | -0.359 | **+0.860** | **+1.416** |
| **Sortino Ratio** | -0.210 | +1.191 | -0.325 | **+0.794** | **+1.321** |
| **Calmar Ratio** | -0.133 | +1.384 | -0.183 | **+0.684** | **+1.580** |
| **Max Drawdown** | -32.66% | -5.27% | -10.57% | **-5.63%** | **-3.58%** |
| **Daily 95% VaR / CVaR** | -1.55% / -2.20% | -0.55% / -0.76% | -0.51% / -0.79% | **-0.42% / -0.68%** | **-0.36% / -0.53%** |
| **Annual Turnover** | 0.33x | 10.16x | 16.04x | **5.48x** | **7.33x** |
| **Breakeven Total Cost** | — | 77.91 bps | — | **77.88 bps** | — |
| **Market Beta / Corr vs. W01** | 1.000 / — | 0.008 / 1.000 | -0.099 / +0.199 | **-0.051 / +0.190** | -0.021 / — |

### Year-by-Year Regime Breakdown (`seed=42`)

| Period | S&P Buy & Hold (Max DD) | Week 03 Baseline (Sharpe / Max DD) | Week 03 Refined (Sharpe / Max DD) | W01+W03 50/50 Blend (Sharpe / Max DD) |
| :--- | ---: | ---: | ---: | ---: |
| **Year 1 — Bull Expansion** | +7.48% (-6.77%) | -0.66% (-0.188 / -4.17%) | **+2.60%** (+0.880 / -2.84%) | **+2.67%** (+0.981 / **-1.81%**) |
| **Year 2 — Rate-Hike Bear + Flash Crash** | -19.12% (-32.66%) | -3.48% (-0.450 / -7.50%) | **+6.85%** (+1.076 / -3.25%) | **+8.86%** (**+1.773** / -3.58%) |
| **Year 3 — Dispersion + V-Reversal** | +0.67% (-11.72%) | -1.66% (-0.418 / -4.31%) | **+2.17%** (+0.633 / -3.52%) | **+5.52%** (+1.378 / **-2.51%**) |

---

## 2. Cross-Universe Behavior & 3-Sleeve All-Weather Blend (`reports/week03_comparison.json`)

Unlike Cross-Sectional Momentum (always 50% long / 50% short) or Cointegrated Pairs (mean-reversion), Time-Series Momentum dynamically adjusts net market exposure based on each asset's own trend persistence:

| Market Universe (`seed=42`, 20 assets, 756d, 7 bps) | Buy & Hold CAGR (Max DD) | Week 03 Baseline CAGR (Sharpe) | Week 03 Refined CAGR (Sharpe / Max DD) | All-Weather 25/50/25 W01+W02+W03 CAGR (Sharpe / Max DD) |
| :--- | ---: | ---: | ---: | ---: |
| **Multi-Regime Stress Panel** (bull + crash + V-rev) | -4.35% (-32.66%) | -1.94% (-0.359) | **+3.85%** (**+0.860** / -5.63%) | **+2.61%** (**+1.220** / **-3.25%**) |
| **Standard GBM Panel** (i.i.d. random walk, zero autocorr.) | -3.73% (-26.08%) | -0.73% (-0.137) | -1.64% (-0.448 / -6.15%) | **+0.22%** (+0.122 / **-3.15%**) |
| **Cointegrated Stat-Arb Panel** (mean-reverting spreads) | +2.52% (-18.80%) | -2.47% (-0.471) | -1.33% (-0.360 / -6.78%) | **+1.23%** (+0.625 / **-2.40%**) |

**Key Structural Findings**:
- **Low Correlation to Week 01 Cross-Sectional Momentum (`+0.190`)**: Even though both are momentum strategies, W01 ranks cross-sectional winners vs. laggards while W03 tracks absolute time-series trends. Blending them 50/50 (`w01_w03_momentum_blend`) lifted Multi-Regime Sharpe from `+1.274` (W01 alone) and `+0.860` (W03 alone) to **`+1.416`** while cutting Max DD to **`-3.58%`**.
- **Balanced 3-Sleeve All-Weather (`25% W01 + 50% W02 + 25% W03`)**: Balancing 50% momentum sleeves (25% X-Sec + 25% TSMOM) with 50% statistical arbitrage (W02 Pairs) remained profitable across **every single universe** (`+2.61%` / `+1.220` Sharpe on Multi-Regime, `+0.22%` on Standard GBM, `+1.23%` on Cointegrated) with Max Drawdown never exceeding **`-3.25%`**.
- **Random-Walk & Mean-Reversion Limitation**: Pure i.i.d. GBM and OU mean-reverting panels lack positive return autocorrelation; TSMOM intentionally requires persistent macro/drift regimes to generate positive standalone expectancy.

---

## 3. Transaction-Cost & Slippage Sensitivity Sweep

Evaluated across `0` to `50` bps total round-trip friction (`reports/week03_refinement_report.json`):

| Total Friction (Commission + Slippage) | Multi-Regime: Baseline CAGR (Sharpe) | Multi-Regime: Refined CAGR (Sharpe) | Standard GBM: Baseline CAGR (Sharpe) | Standard GBM: Refined CAGR (Sharpe) |
| ---: | ---: | ---: | ---: | ---: |
| **0 bps** (0 + 0) | -0.83% (-0.138) | **+4.25% (+0.945)** | +0.11% (+0.047) | -1.33% (-0.360) |
| **2 bps** (2 + 0) | -1.15% (-0.201) | **+4.14% (+0.921)** | -0.13% (-0.005) | -1.42% (-0.385) |
| **5 bps** (3 + 2) | -1.62% (-0.296) | **+3.96% (+0.884)** | -0.49% (-0.085) | -1.55% (-0.423) |
| **7 bps** (5 + 2, Standard) | -1.94% (-0.359) | **+3.85% (+0.860)** | -0.73% (-0.137) | -1.64% (-0.448) |
| **15 bps** (10 + 5) | -3.19% (-0.610) | **+3.40% (+0.762)** | -1.68% (-0.349) | -1.99% (-0.548) |
| **25 bps** (15 + 10) | -4.73% (-0.923) | **+2.83% (+0.639)** | -2.85% (-0.613) | -2.42% (-0.672) |
| **50 bps** (30 + 20) | -8.48% (-1.695) | **+1.43% (+0.335)** | -5.73% (-1.273) | -3.51% (-0.979) |

Cutting annual turnover by **66%** (`16.04x` → `5.48x`) via weekly rebalancing, hysteresis deadbands, and `min_weight_change=0.01` kept Multi-Regime TSMOM solidly profitable even at **50 bps** friction (`+1.43%` CAGR, `77.88 bps` breakeven cost).

---

## 4. Walk-Forward OOS, Parameter Stability, & 6-Seed Monte Carlo

- **Walk-Forward Out-of-Sample Validation** (Multi-Regime Panel, 5 expanding folds, `initial_train_bars=252`, `test_bars=100`, `warmup_bars=130`):
  - Aggregate OOS CAGR: **+1.84%**, OOS Sharpe: **+0.399**, OOS Max DD: **-5.61%**, OOS Turnover: **6.67x**.
  - **Regime-transition signature**: Folds spanning steady directional trends scored strongly positive (Fold 2 Bear Trend: **`+2.096`** OOS Sharpe; Fold 5 Dispersion Trend: **`+2.395`** OOS Sharpe), whereas folds spanning abrupt macro inflection points (Fold 1 Bull→Bear transition: `-1.435`; Fold 4 Bear→V-Reversal: `-1.158`) incurred bounded whipsaw losses capped below `-3.94%` Max DD.
- **Parameter Stability Grid (`lookback_days in {(21, 63, 126), (42, 84, 126)}`, `entry_threshold in {0.15, 0.25, 0.35}`, post-126d slice)**:
  - **6 / 6 configurations profitable**: CAGR ranged from **+2.50% to +4.64%**, Sharpe from **+0.567 to +0.950**, Max DD from **-5.62% to -6.50%**, and turnover from **6.06x to 7.75x**.
- **6-Seed Monte Carlo Robustness (`seeds = [7, 19, 42, 99, 123, 2026]`)**:
  - **Multi-Regime Stress (6-seed mean)**: Baseline `+4.40%` CAGR (`+0.525` Sharpe, `-12.21%` Max DD, `12.72x` turn) → Refined **+5.33% CAGR** (**+0.922** Sharpe, **-6.71%** Max DD, **4.92x** turnover).
  - **Standard GBM (6-seed mean, zero trend persistence)**: Baseline `-1.06%` CAGR (`-0.250` Sharpe, `-10.43%` Max DD, `14.20x` turn) → Refined `-0.82%` CAGR (`-0.311` Sharpe, `-7.92%` Max DD, `4.58x` turnover).

---

## 5. Key Takeaways & Transition to Week 04

1. **Multi-Horizon Smoothing + EWMA Vol Controls Whipsaws**: Replacing single-horizon daily sign flips with a `(42, 84, 126)` continuous `tanh` ensemble, EWMA volatility, and hysteresis deadbands raised 6-seed Multi-Regime Sharpe from `+0.525` to **`+0.922`** while cutting Max DD by **45%** and turnover by **61%**.
2. **True Diversification Across Momentum Styles**: Time-Series Momentum exhibits only `+0.190` return correlation to Week 01 Cross-Sectional Momentum, pushing the 50/50 Momentum Duo to **`+1.416`** Sharpe on the 3-year stress panel.
3. **Next (Week 04)**: Hierarchical Risk Parity (`HRP`) with Macro Volatility Regime Filter (`quantforge.optimization`) to introduce Operations Research covariance clustering and regime-aware portfolio construction.
