# Quant Experiment (`quantforge`)

[![CI](https://github.com/Nikhil-Jaggi/Quant-Experiment/actions/workflows/ci.yml/badge.svg)](https://github.com/Nikhil-Jaggi/Quant-Experiment/actions/workflows/ci.yml)

**Quant Experiment** is an open-source Python quantitative research and backtesting lab that tests **one new systematic strategy every week**, refines it iteratively (risk controls, turnover reduction, walk-forward validation), and benchmarks every strategy head-to-head against an **S&P-style Buy-and-Hold** portfolio across multiple market years and stress events.

---

## Simple Visual Overview

```mermaid
flowchart LR
    A["Multi-Regime Market Data<br/>Bull · Bear · Dispersion · Shocks"] --> B["Weekly Strategy<br/>Signals & Portfolio Weights"]
    B --> C["Lookahead-Free Backtester<br/>1-Bar Lag · 5 bps Cost · 2 bps Slippage"]
    C --> D["Risk & Tearsheet Engine<br/>Sharpe · Max DD · CVaR · Beta"]
    D --> E["Leaderboard & Visual Reports<br/>Strategy vs. S&P Buy & Hold"]
```

### Equity Curve Across 3 Market Regimes & Stress Events
![Quant Experiment Cumulative Return Across 3 Market Regimes](assets/equity_curve.svg)

### Downside Protection by Regime (Max Drawdown)
![Max Drawdown by Market Regime](assets/regime_comparison.svg)

---

## Strategies Tested & Weekly Lab Queue

| Week | Strategy | Type | Status | Multi-Regime CAGR | Sharpe | Max DD | Notes |
| :---: | :--- | :--- | :---: | ---: | ---: | ---: | :--- |
| **Ref** | **S&P-Style Buy & Hold** | Passive Benchmark | Reference | -4.35% | -0.212 | -32.66% | Fully invested equal-weight market holding |
| **01** | **Cross-Sectional Momentum (Baseline)** | Long/Short Equity | Baseline | +4.58% | +0.882 | -4.42% | 126-21 daily rebalance (`33.3x` turnover) |
| **01** | **Cross-Sectional Momentum (Refined)** | Long/Short Equity | **Completed** | **+7.30%** | **+1.274** | **-5.27%** | Biweekly + rank buffer + inv-vol + 6% vol target + `-6%` DD brake (`10.2x` turn) |
| **02** | **Cointegrated Pairs (Baseline)** | Stat-Arb | Baseline | +2.64% *(Coint)* | +0.641 | -4.97% | 126d Engle-Granger (`p<0.05`, `entry_z=2.0`, `exit_z=0.5`, `14.7x` turn) |
| **02** | **Cointegrated Pairs (Refined)** | Stat-Arb | **Completed** | **+4.74%** *(Coint)* | **+1.719** | **-3.39%** | 252d EG + `p<0.02` + `42d` Z + half-life `[2,20]` + frozen per-pair sizing (`10.1x` turn) |
| **01+02** | **Orthogonal Blend (50/50 W01+W02)** | Composite | **Completed** | **+3.42%** *(Stress)* | **+1.136** | **-3.61%** | `CompositeStrategy` netted trend + stat-arb sleeve blend |
| **03** | **Time-Series Momentum (Baseline)** | Trend Following | Baseline | -1.94% *(Stress)* | -0.359 | -10.57% | 126d daily sign TSMOM (`60d` vol, `16.0x` turn) |
| **03** | **Time-Series Momentum (Refined)** | Trend Following | **Completed** | **+3.85%** *(Stress)* | **+0.860** | **-5.63%** | `(42,84,126)` EWMA `tanh` + hysteresis + `8%` vol target (`5.5x` turn) |
| **01+03** | **Momentum Duo (50/50 W01+W03)** | Composite | **Completed** | **+5.65%** *(Stress)* | **+1.416** | **-3.58%** | X-Sec + Time-Series momentum diversification (`+0.19` corr) |
| **01+02+03** | **All-Weather (25/50/25 W01+W02+W03)** | Composite | **Completed** | **+2.61%** *(Stress)* | **+1.220** | **-3.25%** | Positive across Stress, GBM, & Coint panels (`<= 3.25%` Max DD) |
| **04** | **HRP (Baseline, Pure Long-Only)** | Portfolio Opt. (OR) | Baseline | -4.91% *(Stress)* | -0.273 | -32.69% | 126d sample cov + single linkage (`2.60x` turn) |
| **04** | **HRP + Macro Vol Regime Filter (Refined)** | Portfolio Opt. (OR) | **Completed** | **+2.91%** *(Stress)* | **+0.590** | **-7.02%** | Ledoit-Wolf + Ward + Vol/Corr Regime Guard + `8%` vol target (`3.90x` turn) |
| **01+04** | **Momentum + HRP (50/50 W01+W04)** | Composite | **Completed** | **+5.19%** *(Stress)* | **+1.364** | **-3.37%** | `-0.021` corr between W01 & W04 (`-3.37%` Max DD) |
| **01..04** | **All-Weather 4-Sleeve (20/40/20/20)** | Composite | **Completed** | **+2.72%** *(Stress)* | **+1.309** | **-3.21%** | Lower Max DD & turnover across all 3 universes (`<= 3.21%` DD) |
| **05** | Kalman Filter Mean Reversion | Adaptive Stat-Arb | Queued | — | — | — | Dynamic online hedge-ratio estimation |
| **06** | Ledoit-Wolf Min-Variance | Portfolio Opt. (OR) | Queued | — | — | — | Shrinkage covariance defensive portfolio |
| **07** | Black-Litterman + Momentum | Bayesian Allocation | Queued | — | — | — | Equilibrium prior blended with quant views |
| **08** | Short-Term Liquidity Reversal | Mean Reversion | Queued | — | — | — | Short-term liquidity reversal with turnover penalty |

*Full 16-week backlog in [STRATEGIES.md](STRATEGIES.md) · Standardized benchmark table in [LEADERBOARD.md](LEADERBOARD.md).*

---

## Results Across Different Years & Stress Events

Evaluated on a continuous 3-year multi-regime panel (20 correlated assets, 756 trading days, strict 1-bar execution lag, **5 bps commission + 2 bps slippage**):

| Year / Market Event | What Happened in That Regime | S&P Buy & Hold Return (Max DD) | Week 01 Baseline Return (Max DD) | Week 01 Refined Return (Max DD) | Who Won & Why |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Year 1 — Bull Expansion** *(Low-Vol Rally)* | Broad upward drift with low volatility; most assets rose together | **+7.48%** (-6.77%) | +0.46% (-1.95%) | +2.61% (-2.65%) | **Buy & Hold** on total return; **Refined Momentum** cut turnover drag to finish positive (`+0.629` Sharpe). |
| **Year 2 — Rate-Hike Bear + Flash Crash** | Negative drift, high vol, rising correlation, plus a sudden **-9% single-day flash crash** | -19.12% (-32.66%) | +6.55% (-4.42%) | **+10.65%** (-5.27%) | **Refined Momentum** — Inverse-vol sizing and shorting laggards turned a -32.7% crash into `+1.564` Sharpe crisis alpha. |
| **Year 3 — Dispersion Recovery + V-Reversal** | Wide winner/laggard spread plus a sudden **V-shaped reversal shock** where laggards bounced | +0.67% (-11.72%) | +6.86% (-3.45%) | **+8.79%** (-4.66%) | **Refined Momentum** — Cross-sectional dispersion + `-6%` drawdown brake fueled `+1.470` Sharpe through the reversal. |
| **Full 3-Year Multi-Regime Total** | Combined cycle across rally, crash, and recovery | -4.35%/yr (-32.66%) | +4.58%/yr (-4.42%) | **+7.30%/yr** (-5.27%) | **Refined Momentum** — Cut volatility by **63%** (`5.65%` vs `15.39%`), max DD by **84%**, and turnover to `10.16x`. |

> **Week 01 Single-Regime Benchmark (`seed=42`, 126-21 lookback)**: Refined Momentum delivered **+2.44% CAGR** (`+0.453` Sharpe, `-6.34%` Max DD, `10.12x` turnover, `32.37 bps` breakeven friction) vs. **+0.04% CAGR** (`+0.034` Sharpe) for Baseline and **-3.73% CAGR** (`-26.08%` Max DD) for Buy-and-Hold. Walk-forward OOS validation scored **+1.041 Sharpe** across 5 multi-regime folds. See [Week 01 Research Tearsheet](docs/strategies/week01_momentum_findings.md).

---

## Week 02 Highlight: Cointegrated Pairs Trading (Orthogonal Stat-Arb Alpha)

![Week 02 Cointegrated Pairs Equity Curve](assets/week02_pairs_equity.svg)

Evaluated on a 3-year cointegrated panel (20 assets: 6 true cointegrated pairs with OU half-lives of 4–10 days + 8 un-cointegrated decoys, 7 bps friction):
- **Week 02 Refined Pairs** delivered **+4.74% CAGR** (**+1.719 Sharpe**, **-3.39% Max DD**, **10.10x** turnover, **53.23 bps** breakeven cost) vs. **+2.64% CAGR** (`+0.641` Sharpe, `-4.97%` Max DD, `14.67x` turn) for Baseline and **+2.52% CAGR** (`+0.257` Sharpe, `-18.80%` Max DD) for Buy-and-Hold.
- **6-Seed Monte Carlo & Walk-Forward OOS**: Achieved **+8.44% CAGR** (**+2.774 Sharpe**, **-1.98% Max DD**, `14.27x` turn) across 6 cointegrated seeds, **+8.05% CAGR** (`+2.663` Sharpe) under planted structural spread breaks (`break_pair_day=450`), and **+8.25% OOS CAGR** (**+2.140 OOS Sharpe**, 4/4 folds positive) in walk-forward validation.
- **True Portfolio Diversification (`CompositeStrategy`)**: Combining Week 01 Refined Momentum and Week 02 Refined Pairs 50/50 stayed profitable across every regime (**+0.73%** Coint / **+1.23%** Std GBM / **+3.42%** Multi-Regime Stress, all with `<= 4.0%` Max DD). See [Week 02 Research Tearsheet](docs/strategies/week02_pairs_findings.md).

---

## Week 03 Highlight: Time-Series Momentum (Multi-Horizon Trend Following)

![Week 03 Time-Series Momentum Equity Curve](assets/week03_tsmom_equity.svg)

Evaluated on the 3-year Multi-Regime Stress panel (Year 1 Bull Rally → Year 2 Rate-Hike Bear + `-9%` Flash Crash → Year 3 Dispersion + V-Reversal, 7 bps friction):
- **Week 03 Refined TSMOM** delivered **+3.85% CAGR** (**+0.860 Sharpe**, **-5.63% Max DD**, **5.48x** turnover, **77.88 bps** breakeven cost), finishing **positive in all 3 regimes** (`+2.60%` Bull, `+6.85%` Bear Crash, `+2.17%` V-Reversal) vs. **-1.94% CAGR** (`-0.359` Sharpe, `-10.57%` Max DD, `16.04x` turn) for the daily 126d Baseline and **-4.35% CAGR** (`-32.66%` Max DD) for Buy-and-Hold.
- **6-Seed Monte Carlo & Parameter Stability**: Achieved **+5.33% CAGR** (**+0.922 Sharpe**, **-6.71% Max DD**, `4.92x` turn) across 6 multi-regime seeds (`+0.399` Walk-Forward OOS Sharpe, 6/6 stability grid configurations profitable).
- **Momentum Style Diversification & 3-Sleeve All-Weather**: With only `+0.190` correlation to Week 01 Cross-Sectional Momentum, the **50/50 W01+W03 Momentum Duo** lifted Multi-Regime Sharpe to **`+1.416`** (`-3.58%` Max DD), while the **All-Weather 25/50/25 (W01+W02+W03)** blend stayed positive across every universe (**+2.61%** Multi-Regime / **+0.22%** Std GBM / **+1.23%** Coint, all `<= 3.25%` Max DD). See [Week 03 Research Tearsheet](docs/strategies/week03_tsmom_findings.md).

---

## Week 04 Highlight: Hierarchical Risk Parity (HRP) + Macro Volatility Regime Filter

![Week 04 Hierarchical Risk Parity Equity Curve](assets/week04_hrp_equity.svg)

Evaluated on the 3-year Multi-Regime Stress panel (`seed=42`, 7 bps friction) using `quantforge.optimization.hrp` (Ledoit-Wolf shrinkage + Ward clustering + recursive bisection):
- **Week 04 Refined HRP** delivered **+2.91% CAGR** (**+0.590 Sharpe**, **-7.02% Max DD**, **3.90x** turnover, **83.92 bps** breakeven cost) vs. **-4.91% CAGR** (`-0.273` Sharpe, `-32.69%` Max DD, `2.60x` turn) for pure fully-invested HRP Baseline and **-4.35% CAGR** (`-32.66%` Max DD) for Buy-and-Hold.
- **6-Seed Monte Carlo & Parameter Stability**: Cut 6-seed Multi-Regime mean Max DD by **73%** (`-39.13%` → **`-10.55%`**, flipping mean CAGR from `-8.57%` to **`+0.96%`**), achieved **+1.96% OOS CAGR** (**+0.311** OOS Sharpe, **-6.26%** OOS Max DD) in walk-forward validation, and stayed profitable across **6/6** linkage/correlation configurations (`+0.569` to `+0.719` Sharpe).
- **4-Sleeve All-Weather (`20% W01 + 40% W02 + 20% W03 + 20% W04`)**: Adding HRP lifted Multi-Regime Sharpe to **`+1.309`** (`+2.72%` CAGR) while lowering Max Drawdown across **every universe** (**-3.21%** Multi-Regime / **-2.61%** Std GBM / **-2.25%** Coint) and cutting annual turnover to `4.40x`–`6.43x`. See [Week 04 Research Tearsheet](docs/strategies/week04_hrp_findings.md).

---

## Things You Should Consider (Practical Quant Caveats)

Before treating any backtest as live-tradable, keep these real-world constraints in mind:

1. **Turnover & Cost Drag Are Huge**: Daily rank-based rebalancing produced **32x–52x annual turnover** in the Week 01 baseline, costing roughly **2–3%/yr** in friction. Switching to biweekly rebalancing (`rebalance_every=10`) with `rank_buffer=2` hysteresis cut turnover to **~10.1x/yr** and lifted breakeven cost tolerance from `7.54 bps` to `32.37 bps`.
2. **Market-Neutral Strategies Lag in Ripping Bull Markets**: As Year 1 shows, holding 50% long / 50% short intentionally removes market beta—you trade away bull-market upside in exchange for crash protection.
3. **Momentum Crash Risk**: Sharp V-shaped rebounds (like post-crisis rallies) violently squeeze short laggards while leaders stall. Volatility scaling and drawdown brakes are essential.
4. **Shorting & Borrow Costs**: Real-world short legs incur stock-borrow fees, recall risk, and margin financing costs not captured by flat bps commissions alone.
5. **Reproducible Synthetic vs. Live Market Data**: Our CI suite uses deterministic multi-regime simulations so every PR is reproducible offline with zero data-vendor lock-in; live historical equity validation and walk-forward splits are tracked as explicit roadmap milestones.
6. **Lookahead Bias Prevention**: `BacktestEngine` enforces a strict 1-bar execution shift (`weights.shift(1)`) so signals computed at day $t$'s close can only trade on day $t+1$'s return.
7. **Cointegration Structural-Break Risk**: Statistical relationships discovered in a formation window can break out of equilibrium; strict p-value thresholds, OU half-life bounds, disjoint pair reservation, and persistent `stop_z` cooldowns are critical to cap divergence losses.
8. **Trend-Following Whipsaw vs. Regime Persistence**: Time-series momentum thrives in persistent bull/bear macro cycles (`+0.922` 6-seed Multi-Regime Sharpe) but bleeds slowly in pure random-walk or mean-reverting universes; multi-horizon smoothing, hysteresis deadbands, and blending with mean-reversion sleeves (`CompositeStrategy`) mitigate flat-market drag.
9. **Long-Only Risk Parity & Regime-Filter Tradeoffs**: Pure long-only HRP diversifies idiosyncratic risk (`+8.80%` in Year 1 Bull) but still carries ~`1.0` equity beta during correlated macro crashes (`-32.69%` Max DD in Year 2). A causal macro volatility & correlation regime filter slashes crash drawdowns by 73% in stress cycles at the cost of slight cash drag in low-volatility upward drifts.

---

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

# Run full test suite & linter
ruff check .
pytest -v

# Regenerate benchmarks, walk-forward validation, & visual SVG charts
python scripts/run_week01_benchmark.py
python scripts/run_week02_benchmark.py
python scripts/run_week03_benchmark.py
python scripts/run_week04_benchmark.py
python scripts/run_regime_report.py
```

## Project Structure

```text
quantforge/
├── assets/                   # Auto-generated vector SVG charts for README
├── docs/strategies/          # Weekly quantitative research write-ups
├── reports/                  # Machine-readable JSON benchmark outputs
├── scripts/                  # Reproducible benchmark & chart runners
├── src/quantforge/
│   ├── data/                 # Correlated multi-asset, cointegrated, & multi-regime generators
│   ├── strategies/           # Weekly strategies, Buy & Hold benchmark, & CompositeStrategy
│   ├── backtest/             # Lookahead-free backtest engine, cost sweeps, & walk-forward OOS
│   ├── risk/                 # Sharpe, Sortino, Calmar, Max DD, VaR/CVaR, & causal risk controls
│   └── optimization/         # Operations Research & portfolio solvers
├── tests/                    # Automated pytest suite
├── LEADERBOARD.md            # Unified strategy comparison table
└── STRATEGIES.md             # 16-week Strategy-of-the-Week queue
```
