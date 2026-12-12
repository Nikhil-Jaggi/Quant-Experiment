# QuantForge

**QuantForge** is a modular Python quantitative research, portfolio optimization, and strategy backtesting lab. Each week introduces a new systematic strategy—starting from a clean baseline, refining risk controls, transaction-cost robustness, and walk-forward validation across the week, and publishing standardized out-of-sample results to the unified strategy leaderboard.

## Architecture

```text
quantforge/
├── src/quantforge/
│   ├── data/          # Deterministic multi-asset market simulators & data quality checks
│   ├── strategies/    # Strategy-of-the-Week implementations (pluggable Strategy API)
│   ├── backtest/      # Lookahead-free backtester with transaction costs & slippage
│   ├── risk/          # Sharpe, Sortino, Calmar, Max Drawdown, VaR / CVaR, turnover
│   └── optimization/  # Operations Research & portfolio construction solvers
├── tests/             # Unit, statistical, and regression tests (pytest)
├── reports/           # Machine-readable leaderboard & tearsheet artifacts
├── STRATEGIES.md      # Multi-quarter Strategy-of-the-Week research queue
└── LEADERBOARD.md     # Standardized out-of-sample strategy comparison
```

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest -v
```

```python
from quantforge.backtest.engine import BacktestConfig, BacktestEngine
from quantforge.data.synthetic import MarketConfig, generate_correlated_market
from quantforge.strategies.week01_momentum import CrossSectionalMomentum

market = generate_correlated_market(MarketConfig(n_assets=20, n_days=756, seed=42))
strategy = CrossSectionalMomentum(lookback_days=126, skip_days=21, top_k=5)
result = BacktestEngine(BacktestConfig(cost_bps=5.0)).run(market.prices, strategy)

print(result.summary())
```

## Latest Research Findings

**Week 01 — Cross-Sectional Momentum vs. S&P-Style Buy-and-Hold** (`seed=42`, 20 assets, 3-year panel, 7 bps friction):
- **Drawdown & Tail Risk**: Momentum cut Max Drawdown by **68%** (`-8.42%` vs. `-26.08%` for Buy-and-Hold) and compressed daily 95% CVaR from `-1.75%` to `-0.77%`.
- **Market Neutrality**: Achieved near-zero market beta (**`-0.011`**) and outperformed Buy-and-Hold by **+377 bps/yr** (`+0.04%` vs. `-3.73%` CAGR).
- **Key Bottleneck Identified**: Daily rank rebalancing drives **32.6x/yr** turnover (~2.28%/yr cost drag), which is the primary target for Week 01's upcoming refinements (rebalance cadence + volatility scaling).

See [LEADERBOARD.md](LEADERBOARD.md), [Week 01 Research Findings](docs/strategies/week01_momentum_findings.md), and [STRATEGIES.md](STRATEGIES.md).
