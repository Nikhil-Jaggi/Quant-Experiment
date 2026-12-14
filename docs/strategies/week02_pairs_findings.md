# Week 02 Research Tearsheet: Statistical Arbitrage — Cointegrated Pairs Trading

**Baseline**: `week02_cointegrated_pairs` (`formation_window=126`, monthly `formation_interval=21`, `zscore_window=21`, `p_value_threshold=0.05`, `adf_lags=1`, `entry_z=2.0`, `exit_z=0.5`, `max_pairs=5`, hedge-weighted legs, no stop-loss or vol targeting)  
**Refined**: `week02_pairs_refined` (`formation_window=252`, `p_value_threshold=0.02`, `adf_lags=0`, OU half-life filter `[2.0, 20.0]` days, disjoint pair selection `allow_overlapping_assets=False`, `entry_z=1.75`, `exit_z=0.25`, `stop_z=3.75` divergence stop with cooldown, `max_holding_days=35`, inverse-spread-vol sizing, `target_vol=6%`, causal `-5%` drawdown circuit-breaker at `0.50x` scale)  
**Benchmarks**: `benchmark_buy_and_hold` (equal-weight S&P-style holding) & `week01_momentum_refined`  
**Evaluation Setup**: 20 assets, 756 trading days (3 years, `seed=42`), strict 1-bar execution lag, 5 bps commission + 2 bps slippage.

![Week 02 Cointegrated Pairs Equity Curve](../../assets/week02_pairs_equity.svg)

---

## 1. Headline Results on the Cointegrated Stat-Arb Panel (`seed=42`)

Evaluated on `generate_cointegrated_market(seed=42)` (20 correlated assets: 6 true I(1) cointegrated pairs with Ornstein-Uhlenbeck spreads of 4–10 day half-lives + 8 un-cointegrated decoy assets):

| Metric | S&P Buy & Hold | Week 01 Refined Mom. | Week 02 Baseline | Week 02 Refined | Baseline → Refined Delta |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **CAGR** | +2.52% | -3.19% | +2.64% | **+5.22%** | **+258 bps/yr** (+270 bps vs. B&H) |
| **Annualized Volatility** | 12.93% | 3.76% | 4.20% | **3.16%** | **25% lower vol** (-76% vs. B&H) |
| **Sharpe Ratio** | +0.257 | -0.843 | +0.641 | **+1.630** | **+0.989** Sharpe improvement |
| **Sortino Ratio** | +0.257 | -0.714 | +0.636 | **+1.270** | **+0.634** downside efficiency gain |
| **Calmar Ratio** | +0.134 | -0.329 | +0.531 | **+2.327** | **4.4x** drawdown recovery ratio |
| **Max Drawdown** | -18.80% | -9.68% | -4.97% | **-2.24%** | **55% shallower** (-88% vs. B&H) |
| **Daily 95% VaR / CVaR** | -1.38% / -1.72% | -0.43% / -0.61% | -0.41% / -0.58% | **-0.29% / -0.47%** | Tightest tail risk across all models |
| **Annual Turnover** | 0.33x | 5.99x | 14.67x | 18.35x | Moderate stat-arb trading cadence |
| **Breakeven Total Cost** | — | — | 25.35 bps | **35.03 bps** | **+9.68 bps** wider cost cushion |
| **Market Beta / Corr vs. W01** | 1.000 / — | 0.007 / 1.000 | -0.011 / — | **0.017 / +0.008** | Orthogonal to both Market & Momentum |

---

## 2. Cross-Regime Comparison: Where Pairs Trading Works vs. Where It Stays Defensive

Evaluating the **exact same** `week02_pairs_refined` parameters across universes with and without genuine cointegration (`reports/week02_comparison.json`):

| Market Universe (`seed=42`, 20 assets, 756d, 7 bps) | Buy & Hold CAGR (Max DD) | Week 01 Refined CAGR (Sharpe) | Week 02 Baseline CAGR (Sharpe) | Week 02 Refined CAGR (Sharpe / Max DD) |
| :--- | ---: | ---: | ---: | ---: |
| **Cointegrated Stat-Arb Panel** (6 pairs + 8 decoys) | +2.52% (-18.80%) | -3.19% (-0.843) | +2.64% (+0.641) | **+5.22%** (**+1.630** / -2.24%) |
| **Standard GBM Panel** (no true cointegration) | -3.73% (-26.08%) | **+2.44%** (+0.453) | -1.30% (-0.292) | **+1.42%** (**+0.565** / -4.37%) |
| **Multi-Regime Stress Panel** (crash + V-reversal) | -4.35% (-32.66%) | **+7.30%** (**+1.274**) | -1.15% (-0.252) | -0.42% (-0.149 / -5.57%) |

**Key Structural Finding**:
- **True Orthogonal Alpha**: On the cointegrated panel, Week 01 Cross-Sectional Momentum lost `-3.19%` CAGR (`-0.843` Sharpe) because mean-reverting pairs punish trend-chasing, while Week 02 Refined Pairs delivered `+5.22%` CAGR (`+1.630` Sharpe) with **`+0.008` correlation** to Week 01! Conversely, on the Multi-Regime panel (which has strong cross-sectional drift dispersion and macro shocks but zero cointegration), Week 01 thrived (`+7.30%` CAGR) while Week 02's strict `p < 0.02` + half-life gate throttled turnover to `5.84x` and capped Max DD at `-5.57%`.
- **Multiple-Testing Trap in 126-Day Windows**: Testing $\binom{20}{2} = 190$ pairs (380 directional tests) at `p < 0.05` on a 126-day window creates ~10 false-positive pairs per rebalance and suffers OLS attenuation bias. Extending `formation_window` from `126` → `252` days, tightening `p_value_threshold` (`0.05` → `0.02`), using `adf_lags=0` for AR(1) spreads, and filtering half-life to `[2, 20]` days eliminates most spurious pairs (`6.68x` vs `13.93x` turnover on Standard GBM).

---

## 3. Transaction-Cost & Slippage Sensitivity Sweep

Evaluated across `0` to `50` bps total round-trip friction (`reports/week02_refinement_report.json`):

| Total Friction (Commission + Slippage) | Cointegrated: Baseline CAGR (Sharpe) | Cointegrated: Refined CAGR (Sharpe) | Standard GBM: Baseline CAGR (Sharpe) | Standard GBM: Refined CAGR (Sharpe) |
| ---: | ---: | ---: | ---: | ---: |
| **0 bps** (0 + 0) | +3.70% (+0.884) | **+6.58% (+2.040)** | -0.34% (-0.060) | **+1.90% (+0.750)** |
| **2 bps** (2 + 0) | +3.39% (+0.814) | **+6.19% (+1.923)** | -0.61% (-0.126) | **+1.76% (+0.697)** |
| **5 bps** (3 + 2) | +2.94% (+0.710) | **+5.61% (+1.747)** | -1.03% (-0.226) | **+1.56% (+0.618)** |
| **7 bps** (5 + 2, Standard) | +2.64% (+0.641) | **+5.22% (+1.630)** | -1.30% (-0.292) | **+1.42% (+0.565)** |
| **15 bps** (10 + 5) | +1.44% (+0.362) | **+3.69% (+1.158)** | -2.40% (-0.557) | **+0.88% (+0.354)** |
| **25 bps** (15 + 10) | -0.04% (+0.012) | **+1.80% (+0.573)** | -3.75% (-0.884) | **+0.21% (+0.093)** |
| **50 bps** (30 + 20) | -3.64% (-0.851) | -2.76% (-0.809) | -7.05% (-1.676) | -1.45% (-0.535) |

---

## 4. Walk-Forward OOS, Parameter Stability, & 6-Seed Monte Carlo

- **Walk-Forward Out-of-Sample Validation** (Cointegrated Panel, 4 expanding folds, `initial_train_bars=356`, `test_bars=100`, `warmup_bars=252`):
  - Aggregate OOS CAGR: **+3.20%**, OOS Sharpe: **+0.721**, OOS Max DD: **-5.02%**, OOS Turnover: **41.30x**.
  - Fold Sharpes: Fold 1 (`+2.057`), Fold 2 (`+0.666`), Fold 3 (`-0.521`, over-traded `entry_z=1.5 / p<0.05`), Fold 4 (`+1.424`).
- **Parameter Stability Grid (`p_value_threshold in {0.01, 0.02, 0.05}`, `entry_z in {1.5, 1.75, 2.0}`, active post-252d slice)**:
  - **9 / 9 configurations profitable**: CAGR ranged from **+3.20% to +12.88%**, Sharpe from **+0.985 to +2.651**, Max DD from **-1.83% to -4.65%**.
- **6-Seed Monte Carlo Robustness (`seeds = [7, 19, 42, 99, 123, 2026]`)**:
  - **Cointegrated Panel (6-seed mean)**: Baseline `+3.08%` CAGR (`+0.889` Sharpe, `-5.32%` Max DD) → Refined **+7.96% CAGR** (**+2.424** Sharpe, **-2.03%** Max DD, `24.35x` turnover).
  - **Structural-Break Stress Panel (`break_pair_day=450`, 6-seed mean)**: Baseline `+3.15%` CAGR (`+0.909` Sharpe, `-5.47%` Max DD) → Refined **+7.72% CAGR** (**+2.383** Sharpe, **-2.00%** Max DD).
  - **Standard GBM (no cointegration, 6-seed mean)**: Baseline `-0.91%` CAGR (`-0.217` Sharpe, `-9.28%` Max DD, `13.59x` turn) → Refined `-0.65%` CAGR (`-0.305` Sharpe, **-5.98%** Max DD, **6.42x** turnover).

---

## 5. Key Takeaways & Transition to Week 03

1. **Statistical Filtering Matters More Than Trigger Tuning**: Raising `formation_window` to 252 days, lowering `p_value_threshold` to `0.02`, enforcing half-life `[2, 20]` days, and enforcing disjoint pairs generated far larger gains than tweaking `entry_z`.
2. **Risk & Divergence Protection**: Adding `stop_z=3.75` with post-stop cooldown, `max_holding_days=35`, inverse-spread-vol sizing, and a `-5%` drawdown brake kept 6-seed mean Max DD around **`-2.0%`** even with planted structural spread breaks.
3. **Portfolio Complementarity**: Week 02 (`+0.008` correlation vs. Week 01) highlights why combining orthogonal trend and mean-reversion sleeves matters—leading cleanly into **Week 03: Time-Series Momentum (Volatility-Targeted Trend Following)**.
