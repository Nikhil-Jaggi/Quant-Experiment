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
| **01** | **Cross-Sectional Momentum** | Long/Short Equity | **Active** | **+4.59%** | **+0.796** | **-6.80%** | Strong bear/dispersion alpha; refining high turnover |
| **02** | Cointegrated Pairs Trading | Stat-Arb | Queued | — | — | — | Engle-Granger spread z-score mean reversion |
| **03** | Vol-Targeted Trend Following | Time-Series Mom. | Queued | — | — | — | Volatility-scaled directional trend signals |
| **04** | Hierarchical Risk Parity (HRP) | Portfolio Opt. (OR) | Queued | — | — | — | Clustering-based risk allocation + regime filter |
| **05** | Kalman Filter Mean Reversion | Adaptive Stat-Arb | Queued | — | — | — | Dynamic online hedge-ratio estimation |
| **06** | Ledoit-Wolf Min-Variance | Portfolio Opt. (OR) | Queued | — | — | — | Shrinkage covariance defensive portfolio |
| **07** | Black-Litterman + Momentum | Bayesian Allocation | Queued | — | — | — | Equilibrium prior blended with quant views |
| **08** | Purged Walk-Forward ML | Applied ML | Queued | — | — | — | No-lookahead cross-validated signal combiner |

*Full 16-week backlog in [STRATEGIES.md](STRATEGIES.md) · Standardized benchmark table in [LEADERBOARD.md](LEADERBOARD.md).*

---

## Results Across Different Years & Stress Events

Evaluated on a continuous 3-year multi-regime panel (20 correlated assets, 756 trading days, strict 1-bar execution lag, **5 bps commission + 2 bps slippage**):

| Year / Market Event | What Happened in That Regime | S&P Buy & Hold Return (Max DD) | Week 01 Momentum Return (Max DD) | Who Won & Why |
| :--- | :--- | :---: | :---: | :--- |
| **Year 1 — Bull Expansion** *(Low-Vol Rally)* | Broad upward drift with low volatility; most assets rose together | **+7.48%** (-6.77%) | -5.07% (-5.09%) | **Buy & Hold** — In a calm bull market, passive beta beats a dollar-neutral book paying daily rebalance costs. |
| **Year 2 — Rate-Hike Bear + Flash Crash** | Negative drift, high vol, rising correlation, plus a sudden **-9% single-day flash crash** | -19.12% (-32.66%) | **+10.69%** (-3.05%) | **Momentum** — Shorting weak laggards hedged the crash and turned a severe drawdown into positive crisis alpha (`1.64` Sharpe). |
| **Year 3 — Dispersion Recovery + V-Reversal** | Wide winner/laggard spread plus a sudden **V-shaped reversal shock** where laggards bounced | +0.67% (-11.72%) | **+8.88%** (-4.82%) | **Momentum** — High cross-sectional dispersion fueled `1.26` Sharpe even after absorbing the reversal shock. |
| **Full 3-Year Multi-Regime Total** | Combined cycle across rally, crash, and recovery | -4.35%/yr (-32.66%) | **+4.59%/yr** (-6.80%) | **Momentum** — Cut volatility by **62%** (`5.85%` vs `15.39%`) and max drawdown by **79%**. |

> **Single-Regime Stress Benchmark (`seed=42`, 126-21 lookback)**: Momentum delivered **+0.04% CAGR** (`-8.42%` Max DD, `-0.011` market beta) vs. **-3.73% CAGR** (`-26.08%` Max DD) for Buy-and-Hold. See [Week 01 Research Findings](docs/strategies/week01_momentum_findings.md).

---

## Things You Should Consider (Practical Quant Caveats)

Before treating any backtest as live-tradable, keep these real-world constraints in mind:

1. **Turnover & Cost Drag Are Huge**: Daily rank-based rebalancing produced **32x–52x annual turnover** in the Week 01 baseline, costing roughly **2–3%/yr** in friction. Real deployments require weekly/monthly rebalancing or rank-buffer hysteresis.
2. **Market-Neutral Strategies Lag in Ripping Bull Markets**: As Year 1 shows, holding 50% long / 50% short intentionally removes market beta—you trade away bull-market upside in exchange for crash protection.
3. **Momentum Crash Risk**: Sharp V-shaped rebounds (like post-crisis rallies) violently squeeze short laggards while leaders stall. Volatility scaling and drawdown brakes are essential.
4. **Shorting & Borrow Costs**: Real-world short legs incur stock-borrow fees, recall risk, and margin financing costs not captured by flat bps commissions alone.
5. **Reproducible Synthetic vs. Live Market Data**: Our CI suite uses deterministic multi-regime simulations so every PR is reproducible offline with zero data-vendor lock-in; live historical equity validation and walk-forward splits are tracked as explicit roadmap milestones.
6. **Lookahead Bias Prevention**: `BacktestEngine` enforces a strict 1-bar execution shift (`weights.shift(1)`) so signals computed at day $t$'s close can only trade on day $t+1$'s return.

---

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

# Run full test suite & linter
ruff check .
pytest -v

# Regenerate multi-regime benchmarks & visual SVG charts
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
│   ├── data/                 # Correlated multi-asset & multi-regime generators
│   ├── strategies/           # Strategy-of-the-Week modules + Buy & Hold benchmark
│   ├── backtest/             # Lookahead-free backtest engine with costs & slippage
│   ├── risk/                 # Sharpe, Sortino, Calmar, Max DD, VaR / CVaR
│   └── optimization/         # Operations Research & portfolio solvers
├── tests/                    # Automated pytest suite
├── LEADERBOARD.md            # Unified strategy comparison table
└── STRATEGIES.md             # 16-week Strategy-of-the-Week queue
```
