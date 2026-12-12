"""Benchmark runner comparing QuantForge strategies against buy-and-hold."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from quantforge.backtest.engine import BacktestConfig, BacktestEngine, BacktestResult
from quantforge.data.synthetic import MarketConfig, generate_correlated_market
from quantforge.strategies.benchmark import BuyAndHoldBenchmark
from quantforge.strategies.week01_momentum import CrossSectionalMomentum


def compute_beta_and_corr(strategy_ret: np.ndarray, bench_ret: np.ndarray) -> tuple[float, float]:
    """Return (beta, pearson_corr) of strategy returns relative to benchmark."""
    var_b = float(np.var(bench_ret, ddof=1))
    if var_b <= 1e-12:
        return 0.0, 0.0
    cov = float(np.cov(strategy_ret, bench_ret, ddof=1)[0, 1])
    beta = cov / var_b
    corr = float(np.corrcoef(strategy_ret, bench_ret)[0, 1])
    return beta, corr


def run_week01_comparison() -> dict[str, dict]:
    """Run Week 01 Cross-Sectional Momentum vs S&P-style Buy-and-Hold benchmark."""
    market = generate_correlated_market(MarketConfig(n_assets=20, n_days=756, seed=42))
    engine = BacktestEngine(BacktestConfig(cost_bps=5.0, slippage_bps=2.0))

    bench_res: BacktestResult = engine.run(market.prices, BuyAndHoldBenchmark())
    mom_res: BacktestResult = engine.run(
        market.prices, CrossSectionalMomentum(lookback_days=126, skip_days=21, top_k=5)
    )

    # Evaluate on the active post-warmup window (after 126-day momentum lookback)
    active_slice = slice(127, None)
    beta, corr = compute_beta_and_corr(
        mom_res.net_returns.iloc[active_slice].to_numpy(),
        bench_res.net_returns.iloc[active_slice].to_numpy(),
    )

    return {
        "benchmark": {**bench_res.summary(), "beta_vs_bench": 1.0, "corr_vs_bench": 1.0},
        "week01_momentum": {
            **mom_res.summary(),
            "beta_vs_bench": round(beta, 3),
            "corr_vs_bench": round(corr, 3),
        },
    }


if __name__ == "__main__":
    results = run_week01_comparison()
    out_path = Path("reports/week01_comparison.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))
