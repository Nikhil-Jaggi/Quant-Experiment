# Week 02 Research Tearsheet: Statistical Arbitrage — Cointegrated Pairs Trading

**Baseline**: `week02_cointegrated_pairs` (`formation_window=126`, monthly `formation_interval=21`, `zscore_window=21`, `p_value_threshold=0.05`, `adf_lags=1`, `entry_z=2.0`, `exit_z=0.5`, `max_pairs=5`, hedge-weighted legs, no stop-loss or vol targeting)  
**Refined**: `week02_pairs_refined` (`formation_window=252`, `zscore_window=42`, `p_value_threshold=0.02`, `adf_lags=0`, OU half-life filter `[2.0, 20.0]` days, disjoint pair selection `allow_overlapping_assets=False`, `entry_z=1.75`, `exit_z=0.25`, `stop_z=3.75` divergence stop with persistent cooldown, `max_holding_days=35`, independent per-pair risk budgeting `independent_pair_sizing=True` with `max_pair_leverage=0.45` and `target_vol=6%`, causal `-5%` drawdown circuit-breaker at `0.50x` scale)  
**Orthogonal Blend**: `w01_w02_orthogonal_blend` (`CompositeStrategy` 50/50 netted blend of `week01_momentum_refined` + `week02_pairs_refined`)  
**Benchmarks**: `benchmark_buy_and_hold` (equal-weight S&P-style holding) & `week01_momentum_refined`  
**Evaluation Setup**: 20 assets, 756 trading days (3 years, `seed=42`), strict 1-bar execution lag, 5 bps commission + 2 bps slippage.

![Week 02 Cointegrated Pairs Equity Curve](../../assets/week02_pairs_equity.svg)

---

## 1. Headline Results on the Cointegrated Stat-Arb Panel (`seed=42`)

Evaluated on `generate_cointegrated_market(seed=42)` (20 correlated assets: 6 true I(1) cointegrated pairs with Ornstein-Uhlenbeck spreads of 4–10 day half-lives + 8 un-cointegrated decoy assets):

| Metric | S&P Buy & Hold | Week 01 Refined Mom. | Week 02 Baseline | Week 02 Refined | Baseline → Refined Delta |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **CAGR** | +2.52% | -3.19% | +2.64% | **+4.74%** | **+210 bps/yr** (+222 bps vs. B&H) |
| **Annualized Volatility** | 12.93% | 3.76% | 4.20% | **2.72%** | **35% lower vol** (-79% vs. B&H) |
| **Sharpe Ratio** | +0.257 | -0.843 | +0.641 | **+1.719** | **+1.078** Sharpe improvement |
| **Sortino Ratio** | +0.257 | -0.714 | +0.636 | **+1.405** | **+0.769** downside efficiency gain |
| **Calmar Ratio** | +0.134 | -0.329 | +0.531 | **+1.399** | **2.6x** drawdown recovery ratio |
| **Max Drawdown** | -18.80% | -9.68% | -4.97% | **-3.39%** | **32% shallower** (-82% vs. B&H) |
| **Daily 95% VaR / CVaR** | -1.38% / -1.72% | -0.43% / -0.61% | -0.41% / -0.58% | **-0.27% / -0.38%** | Tightest tail risk across all models |
| **Annual Turnover** | 0.33x | 5.99x | 14.67x | **10.10x** | **31% lower turnover** than baseline |
| **Breakeven Total Cost** | — | — | 25.35 bps | **53.23 bps** | **+27.88 bps** wider cost cushion |
| **Market Beta / Corr vs. W01** | 1.000 / — | 0.007 / 1.000 | -0.011 / — | **0.002 / +0.053** | Orthogonal to both Market & Momentum |

---

## 2. Cross-Regime Comparison & Orthogonal Blend (`CompositeStrategy`)

Evaluating the **exact same** `week02_pairs_refined` parameters and `w01_w02_orthogonal_blend` (`50%` Week 01 + `50%` Week 02 netted via `CompositeStrategy`) across universes with and without genuine cointegration (`reports/week02_comparison.json`):

| Market Universe (`seed=42`, 20 assets, 756d, 7 bps) | Buy & Hold CAGR (Max DD) | Week 01 Refined CAGR (Sharpe) | Week 02 Refined CAGR (Sharpe / Max DD) | 50/50 W01+W02 Blend CAGR (Sharpe / Max DD) |
| :--- | ---: | ---: | ---: | ---: |
| **Cointegrated Stat-Arb Panel** (6 pairs + 8 decoys) | +2.52% (-18.80%) | -3.19% (-0.843) | **+4.74%** (**+1.719** / -3.39%) | **+0.73%** (+0.319 / **-3.10%**) |
| **Standard GBM Panel** (no true cointegration) | -3.73% (-26.08%) | **+2.44%** (+0.453) | -0.05% (-0.016 / -4.90%) | **+1.23%** (+0.432 / **-3.99%**) |
| **Multi-Regime Stress Panel** (crash + V-reversal) | -4.35% (-32.66%) | **+7.30%** (**+1.274**) | -0.39% (-0.206 / -5.55%) | **+3.42%** (**+1.136** / **-3.61%**) |

**Key Structural Findings**:
- **True Orthogonal Alpha & All-Weather Blending**: On the cointegrated panel, Week 01 Momentum lost `-3.19%` CAGR (`-0.843` Sharpe) because mean-reverting pairs punish trend-chasing, while Week 02 Refined Pairs delivered `+4.74%` CAGR (`+1.719` Sharpe) with `0.002` market beta. Combining them 50/50 via `CompositeStrategy` stayed positive with **<= 4.0% Max DD across every single regime** (`+0.319` Sharpe on Cointegrated, `+0.432` on Standard GBM, `+1.136` on Multi-Regime Stress), while cutting combined turnover via internal position netting (`6.46x`–`8.00x`).
- **Eliminating Cross-Pair Resize Churn & Rolling Mean Chasing**: Coupled portfolio-level volatility resizing previously forced unnecessary turnover (`2.42x/yr`) on already-open pairs whenever another pair opened or closed, while a 21-day `zscore_window` chased short-term spread excursions. Freezing each trade's spread-risk budget at entry (`independent_pair_sizing=True`), widening `zscore_window` from `21` → `42` days, and preserving `stop_z` cooldown across monthly re-formations slashed turnover on `seed=42` from `18.35x` → `10.10x` and lifted breakeven friction from `35.03 bps` → `53.23 bps`.
- **Multiple-Testing Trap in 126-Day Windows**: Testing $\binom{20}{2} = 190$ pairs (380 directional tests) at `p < 0.05` on a 126-day window creates false-positive pairs per rebalance. Extending `formation_window` to `252` days, tightening `p_value_threshold` (`0.05` → `0.02`), and gating half-life to `[2, 20]` days throttles Standard GBM turnover down to `3.29x/yr` (`-0.05%` CAGR) vs `13.93x/yr` (`-1.30%` CAGR) for Baseline.

---

## 3. Transaction-Cost & Slippage Sensitivity Sweep

Evaluated across `0` to `50` bps total round-trip friction (`reports/week02_refinement_report.json`):

| Total Friction (Commission + Slippage) | Cointegrated: Baseline CAGR (Sharpe) | Cointegrated: Refined CAGR (Sharpe) | Standard GBM: Baseline CAGR (Sharpe) | Standard GBM: Refined CAGR (Sharpe) |
| ---: | ---: | ---: | ---: | ---: |
| **0 bps** (0 + 0) | +3.70% (+0.884) | **+5.49% (+1.974)** | -0.34% (-0.060) | **+0.18% (+0.103)** |
| **2 bps** (2 + 0) | +3.39% (+0.814) | **+5.27% (+1.901)** | -0.61% (-0.126) | **+0.12% (+0.069)** |
| **5 bps** (3 + 2) | +2.94% (+0.710) | **+4.96% (+1.792)** | -1.03% (-0.226) | **+0.02% (+0.018)** |
| **7 bps** (5 + 2, Standard) | +2.64% (+0.641) | **+4.74% (+1.719)** | -1.30% (-0.292) | **-0.05% (-0.016)** |
| **15 bps** (10 + 5) | +1.44% (+0.362) | **+3.90% (+1.423)** | -2.40% (-0.557) | **-0.31% (-0.151)** |
| **25 bps** (15 + 10) | -0.04% (+0.012) | **+2.86% (+1.049)** | -3.75% (-0.884) | **-0.64% (-0.319)** |
| **50 bps** (30 + 20) | -3.64% (-0.851) | **+0.29% (+0.118)** | -7.05% (-1.676) | **-1.46% (-0.729)** |

---

## 4. Walk-Forward OOS, Parameter Stability, & 6-Seed Monte Carlo

- **Walk-Forward Out-of-Sample Validation** (Cointegrated Panel, 4 expanding folds, `initial_train_bars=356`, `test_bars=100`, `warmup_bars=252`):
  - Aggregate OOS CAGR: **+8.25%**, OOS Sharpe: **+2.140**, OOS Max DD: **-3.71%**, OOS Turnover: **19.94x**.
  - **4 / 4 folds positive**: Fold 1 (`+2.367`), Fold 2 (`+2.361`), Fold 3 (`+0.355`), Fold 4 (`+3.585`).
- **Parameter Stability Grid (`p_value_threshold in {0.01, 0.02, 0.05}`, `entry_z in {1.5, 1.75, 2.0}`, active post-252d slice)**:
  - **9 / 9 configurations profitable**: CAGR ranged from **+3.55% to +14.76%**, Sharpe from **+1.426 to +3.418**, Max DD from **-1.52% to -4.43%**.
- **6-Seed Monte Carlo Robustness (`seeds = [7, 19, 42, 99, 123, 2026]`)**:
  - **Cointegrated Panel (6-seed mean)**: Baseline `+3.08%` CAGR (`+0.889` Sharpe, `-5.32%` Max DD, `14.38x` turn) → Refined **+8.44% CAGR** (**+2.774** Sharpe, **-1.98%** Max DD, **14.27x** turnover).
  - **Structural-Break Stress Panel (`break_pair_day=450`, 6-seed mean)**: Baseline `+3.15%` CAGR (`+0.909` Sharpe, `-5.47%` Max DD) → Refined **+8.05% CAGR** (**+2.663** Sharpe, **-1.98%** Max DD, **13.84x** turnover).
  - **Standard GBM (no cointegration, 6-seed mean)**: Baseline `-0.91%` CAGR (`-0.217` Sharpe, `-9.28%` Max DD, `13.59x` turn) → Refined **-0.23% CAGR** (**-0.117** Sharpe, **-4.53%** Max DD, **4.02x** turnover).

---

## 5. Key Takeaways & Transition to Week 03

1. **Statistical Filtering & Clean Sizing Both Matter**: Tightening `p < 0.02` + half-life `[2, 20]` + disjoint pairs eliminates spurious random-walk pairs, while frozen independent per-pair risk budgeting + 42-day Z-score stabilization lifts 6-seed mean Sharpe to **`+2.774`** and Walk-Forward OOS Sharpe to **`+2.140`** at half the turnover.
2. **Divergence Protection**: `stop_z=3.75` with persistent cooldown across formation refreshes, `max_holding_days=35`, and a `-5%` drawdown brake keep 6-seed mean Max DD at **`-1.98%`** even under planted structural breaks.
3. **Portfolio Complementarity**: Netting Week 01 Momentum and Week 02 Pairs via `CompositeStrategy` produces positive risk-adjusted returns across every tested market regime—leading cleanly into **Week 03: Time-Series Momentum (Volatility-Targeted Trend Following)**.
4. **Causal Risk Hardening & Verification**: Shared `CausalDrawdownBreaker` and `compute_vol_target_scalar` (`quantforge.risk.controls`), open-position asset reservation prior to flat slots (`allow_overlapping_assets=False`), and vectorized batched ADF (`_adf_t_stat_batch`) were verified bit-for-bit identical across all `reports/week02_*.json` and `assets/week02_pairs_equity.svg` benchmarks.
