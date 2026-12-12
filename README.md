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

## Research Cadence

See [STRATEGIES.md](STRATEGIES.md) for the active weekly research queue and [LEADERBOARD.md](LEADERBOARD.md) for current benchmark results.
