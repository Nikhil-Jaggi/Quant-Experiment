# Week 01 Research Tearsheet: Cross-Sectional Momentum (Baseline & Refined)

**Baseline**: `week01_cross_sectional_momentum` (126-day lookback, 21-day skip, top-5 long / bottom-5 short, daily equal-weight dollar-neutral)  
**Refined**: `week01_momentum_refined` (126-day lookback, 21-day skip, biweekly `rebalance_every=10`, `rank_buffer=2` hysteresis, 20-day inverse-vol leg sizing, `target_vol=6%`, causal `-6%` drawdown circuit-breaker at `0.50x` scale)  
**Benchmark**: `benchmark_buy_and_hold` (equal-weight S&P-style fully-invested holding)  
**Evaluation Setup**: 20 correlated assets, 756 trading days (3 years, `seed=42`), strict 1-bar execution lag, 5 bps commission + 2 bps slippage.

---

## 1. Headline Results (Standard Single-Regime Benchmark, `seed=42`)

| Metric | S&P-Style Buy & Hold | Week 01 Baseline | Week 01 Refined | Baseline → Refined Delta |
| :--- | ---: | ---: | ---: | :--- |
| **CAGR** | -3.73% | +0.04% | **+2.44%** | **+240 bps/yr** (+617 bps vs. B&H) |
| **Annualized Volatility** | 13.95% | 5.28% | **5.67%** | Tightly anchored near 6% target |
| **Sharpe Ratio** | -0.203 | +0.034 | **+0.453** | **+0.419** Sharpe improvement |
| **Sortino Ratio** | -0.206 | +0.029 | **+0.419** | **+0.390** downside efficiency gain |
| **Calmar Ratio** | -0.143 | +0.004 | **+0.384** | Strong recovery efficiency |
| **Max Drawdown** | -26.08% | -8.42% | **-6.34%** | **25% shallower** vs. baseline (-76% vs. B&H) |
| **Daily 95% VaR / CVaR** | -1.50% / -1.75% | -0.58% / -0.77% | **-0.58% / -0.78%** | Tail risk < half of Buy & Hold |
| **Annual Turnover** | 0.33x | 32.60x | **10.12x** | **69% turnover reduction** |
| **Breakeven Total Cost** | — | 7.54 bps | **32.37 bps** | **4.3x wider** cost cushion |
| **Market Beta / Correlation** | 1.000 / 1.000 | -0.011 / -0.026 | **-0.044 / -0.100** | True market-neutral profile |

---

## 2. Multi-Regime Stress Evaluation (`seed=42`, 3 Years + Macro Shocks)

Across the continuous 3-year multi-regime panel (Bull Rally → Rate-Hike Bear + `-9%` Flash Crash → Dispersion Recovery + V-Reversal):

| Period | S&P Buy & Hold Return (Max DD) | Week 01 Baseline Return (Max DD) | Week 01 Refined Return (Max DD) | Refined Sharpe |
| :--- | ---: | ---: | ---: | ---: |
| **Year 1 — Bull Expansion** | +7.48% (-6.77%) | +0.46% (-1.95%) | **+2.61%** (-2.65%) | **+0.629** |
| **Year 2 — Rate-Hike Bear + Flash Crash** | -19.12% (-32.66%) | +6.55% (-4.42%) | **+10.65%** (-5.27%) | **+1.564** |
| **Year 3 — Dispersion + V-Reversal** | +0.67% (-11.72%) | +6.86% (-3.45%) | **+8.79%** (-4.66%) | **+1.470** |
| **Full 3-Year Multi-Regime Total** | -4.35%/yr (-32.66%) | +4.58%/yr (-4.42%) | **+7.30%/yr** (-5.27%) | **+1.274** |

- **All three regimes positive**: Unlike the earlier 63/10 daily variant (which lost `-5.07%` in Year 1's bull rally due to high daily rebalance friction), the refined `126/21` strategy remained profitable in every regime while cutting full-cycle turnover from `33.33x` to **`10.16x`**.

---

## 3. Transaction-Cost & Slippage Sensitivity Sweep

Evaluated across total execution friction (`cost_bps + slippage_bps`) from `0` to `50` bps (`reports/week01_refinement_report.json`):

| Total Friction (Commission + Slippage) | Standard: Baseline CAGR (Sharpe) | Standard: Refined CAGR (Sharpe) | Multi-Regime: Baseline CAGR (Sharpe) | Multi-Regime: Refined CAGR (Sharpe) |
| ---: | ---: | ---: | ---: | ---: |
| **0 bps** (0 + 0) | +2.35% (+0.466) | **+3.16% (+0.578)** | +7.05% (+1.329) | **+8.06% (+1.401)** |
| **2 bps** (2 + 0) | +1.68% (+0.342) | **+2.96% (+0.542)** | +6.34% (+1.201) | **+7.84% (+1.365)** |
| **5 bps** (3 + 2) | +0.69% (+0.157) | **+2.64% (+0.489)** | +5.28% (+1.010) | **+7.51% (+1.311)** |
| **7 bps** (5 + 2, Standard) | +0.04% (+0.034) | **+2.44% (+0.453)** | +4.58% (+0.882) | **+7.30% (+1.274)** |
| **15 bps** (10 + 5) | -2.54% (-0.460) | **+1.61% (+0.309)** | +1.83% (+0.372) | **+6.43% (+1.128)** |
| **25 bps** (15 + 10) | -5.67% (-1.072) | **+0.58% (+0.131)** | -1.51% (-0.262) | **+5.35% (+0.944)** |
| **50 bps** (30 + 20) | -13.06% (-2.561) | -1.93% (-0.306) | -9.39% (-1.806) | **+2.70% (+0.488)** |

**Takeaway**: Daily rebalancing barely survives standard 7 bps friction on the single-regime panel (breakeven **7.54 bps**). Biweekly cadence + rank-buffer hysteresis raises breakeven friction tolerance to **32.37 bps** (Standard) and **77.91 bps** (Multi-Regime).

---

## 4. Walk-Forward Out-of-Sample Validation & Multi-Seed Robustness

Expanding-window walk-forward validation (`initial_train_bars=252`, `test_bars=100`, `warmup_bars=140`, 5 contiguous OOS folds selecting among `(lookback_days, skip_days) in {(63, 10), (126, 21)}` and `rebalance_every in {5, 10, 21}`):

- **Multi-Regime Walk-Forward OOS (all 5 folds positive)**:
  - Aggregate OOS CAGR: **+7.29%**, OOS Sharpe: **+1.041**, OOS Max DD: **-5.87%**, OOS Turnover: **11.10x**.
  - Fold OOS Sharpes: Fold 1 (`+0.141`), Fold 2 (`+1.126`), Fold 3 (`+3.477`), Fold 4 (`+0.271`), Fold 5 (`+0.858`).
- **Standard Single-Regime Walk-Forward OOS**:
  - Aggregate OOS CAGR: **+0.86%**, OOS Sharpe: **+0.170**, OOS Max DD: **-7.12%**, OOS Turnover: **16.91x**.
  - Outperforms both static baseline (`+0.04%` CAGR, `+0.034` Sharpe) and Buy & Hold (`-3.73%` CAGR).
- **6-Seed Monte Carlo Robustness (`seeds = [7, 19, 42, 99, 123, 2026]`)**:
  - **Standard GBM (6-seed mean)**: Baseline `-1.31%` CAGR (`-0.238` Sharpe, `-12.02%` Max DD, `33.59x` turnover) → Refined **+1.84% CAGR** (**+0.348** Sharpe, **-7.93%** Max DD, **8.64x** turnover).
  - **Multi-Regime (6-seed mean)**: Baseline `+3.05%` CAGR (`+0.639` Sharpe, `-8.69%` Max DD, `33.39x` turnover) → Refined **+4.96% CAGR** (**+0.912** Sharpe, **-7.32%** Max DD, **8.89x** turnover).

---

## 5. Key Takeaways & Transition to Week 02

1. **Turnover control unlocked the alpha**: Cutting turnover by ~69–74% via `rebalance_every=10` and `rank_buffer=2` turned a negative-expectancy 6-seed GBM strategy (`-1.31%` mean CAGR) into a consistently positive one (`+1.84%` mean CAGR).
2. **Causal risk controls bound tail drawdowns**: Inverse-volatility weighting + 6% vol targeting + the `-6%` drawdown circuit-breaker kept 6-seed mean Max Drawdown under `-8%` in both single-regime and multi-regime panels with zero lookahead bias.
3. **Next (Week 02)**: Cointegrated Pairs Trading (`Engle-Granger + z-score entry/exit`) to test statistical arbitrage mean-reversion alpha against Buy-and-Hold and Week 01 Momentum.
