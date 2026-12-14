"""Week 01 benchmark, refinement ablation, cost sweep, and walk-forward validation runner."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from quantforge.backtest.engine import BacktestConfig, BacktestEngine, BacktestResult
from quantforge.backtest.validation import (
    estimate_breakeven_total_bps,
    parameter_stability_grid,
    run_cost_sensitivity_sweep,
    walk_forward_validate,
)
from quantforge.data.regimes import build_multi_regime_prices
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


def make_baseline_momentum() -> CrossSectionalMomentum:
    return CrossSectionalMomentum(
        lookback_days=126,
        skip_days=21,
        top_k=5,
        name="week01_cross_sectional_momentum",
    )


def make_refined_momentum() -> CrossSectionalMomentum:
    return CrossSectionalMomentum(
        lookback_days=126,
        skip_days=21,
        top_k=5,
        rebalance_every=10,
        rank_buffer=2,
        vol_lookback=20,
        target_vol=0.06,
        max_drawdown_limit=-0.06,
        drawdown_scale=0.50,
        name="week01_momentum_refined",
    )


def run_week01_comparison() -> dict[str, dict]:
    """Run Week 01 Baseline & Refined Momentum vs S&P-style Buy-and-Hold benchmark."""
    market = generate_correlated_market(MarketConfig(n_assets=20, n_days=756, seed=42))
    engine = BacktestEngine(BacktestConfig(cost_bps=5.0, slippage_bps=2.0))

    bench_res: BacktestResult = engine.run(market.prices, BuyAndHoldBenchmark())
    base_res: BacktestResult = engine.run(market.prices, make_baseline_momentum())
    ref_res: BacktestResult = engine.run(market.prices, make_refined_momentum())

    active_slice = slice(127, None)
    base_beta, base_corr = compute_beta_and_corr(
        base_res.net_returns.iloc[active_slice].to_numpy(),
        bench_res.net_returns.iloc[active_slice].to_numpy(),
    )
    ref_beta, ref_corr = compute_beta_and_corr(
        ref_res.net_returns.iloc[active_slice].to_numpy(),
        bench_res.net_returns.iloc[active_slice].to_numpy(),
    )

    return {
        "benchmark": {**bench_res.summary(), "beta_vs_bench": 1.0, "corr_vs_bench": 1.0},
        "week01_momentum": {
            **base_res.summary(),
            "beta_vs_bench": round(base_beta, 3),
            "corr_vs_bench": round(base_corr, 3),
        },
        "week01_momentum_refined": {
            **ref_res.summary(),
            "beta_vs_bench": round(ref_beta, 3),
            "corr_vs_bench": round(ref_corr, 3),
        },
    }


def run_week01_refinement_study() -> dict:
    """Run cost sweep, multi-seed Monte Carlo, parameter stability, and walk-forward OOS."""
    std_prices = generate_correlated_market(MarketConfig(n_assets=20, n_days=756, seed=42)).prices
    reg_prices, _ = build_multi_regime_prices(n_assets=20, seed=42)

    base = make_baseline_momentum()
    refined = make_refined_momentum()

    cost_pairs = [
        (0.0, 0.0),
        (2.0, 0.0),
        (3.0, 2.0),
        (5.0, 2.0),
        (10.0, 5.0),
        (15.0, 10.0),
        (30.0, 20.0),
    ]
    std_sweep = [
        r.to_dict()
        for r in run_cost_sensitivity_sweep(
            std_prices, {"baseline": base, "refined": refined}, cost_pairs
        )
    ]
    reg_sweep = [
        r.to_dict()
        for r in run_cost_sensitivity_sweep(
            reg_prices, {"baseline": base, "refined": refined}, cost_pairs
        )
    ]

    breakeven = {
        "standard_baseline_bps": round(estimate_breakeven_total_bps(std_prices, base) or 0.0, 2),
        "standard_refined_bps": round(estimate_breakeven_total_bps(std_prices, refined) or 0.0, 2),
        "multi_regime_baseline_bps": round(
            estimate_breakeven_total_bps(reg_prices, base) or 0.0, 2
        ),
        "multi_regime_refined_bps": round(
            estimate_breakeven_total_bps(reg_prices, refined) or 0.0, 2
        ),
    }

    wf_grid = [
        {
            "lookback_days": lb,
            "skip_days": sk,
            "rebalance_every": rb,
            "rank_buffer": 2,
            "vol_lookback": 20,
            "target_vol": 0.06,
            "max_drawdown_limit": -0.06,
            "drawdown_scale": 0.50,
        }
        for lb, sk in [(63, 10), (126, 21)]
        for rb in [5, 10, 21]
    ]

    def factory(p: dict) -> CrossSectionalMomentum:
        return CrossSectionalMomentum(top_k=5, **p)

    wf_std = walk_forward_validate(
        std_prices, wf_grid, factory, initial_train_bars=252, test_bars=100, warmup_bars=140
    )
    wf_reg = walk_forward_validate(
        reg_prices, wf_grid, factory, initial_train_bars=252, test_bars=100, warmup_bars=140
    )

    stability_reg = parameter_stability_grid(reg_prices, wf_grid, factory, warmup_bars=140)
    stability_std = parameter_stability_grid(std_prices, wf_grid, factory, warmup_bars=140)

    seeds = [7, 19, 42, 99, 123, 2026]
    engine = BacktestEngine(BacktestConfig(cost_bps=5.0, slippage_bps=2.0))
    multi_seed = {}
    for label, builder in [("standard_gbm", base), ("standard_gbm_refined", refined)]:
        px_fn = lambda sd: generate_correlated_market(  # noqa: E731
            MarketConfig(n_assets=20, n_days=756, seed=sd)
        ).prices
        runs = [engine.run(px_fn(sd), builder) for sd in seeds]
        multi_seed[label] = {
            "mean_cagr": round(float(np.mean([r.metrics.cagr for r in runs])), 4),
            "mean_sharpe": round(float(np.mean([r.metrics.sharpe for r in runs])), 3),
            "mean_max_dd": round(float(np.mean([r.metrics.max_drawdown for r in runs])), 4),
            "mean_turnover": round(float(np.mean([r.annual_turnover for r in runs])), 2),
        }
    for label, builder in [("multi_regime_base", base), ("multi_regime_refined", refined)]:
        runs = [
            engine.run(build_multi_regime_prices(n_assets=20, seed=sd)[0], builder)
            for sd in seeds
        ]
        multi_seed[label] = {
            "mean_cagr": round(float(np.mean([r.metrics.cagr for r in runs])), 4),
            "mean_sharpe": round(float(np.mean([r.metrics.sharpe for r in runs])), 3),
            "mean_max_dd": round(float(np.mean([r.metrics.max_drawdown for r in runs])), 4),
            "mean_turnover": round(float(np.mean([r.annual_turnover for r in runs])), 2),
        }

    return {
        "breakeven_total_bps": breakeven,
        "cost_sweep_standard": std_sweep,
        "cost_sweep_multi_regime": reg_sweep,
        "walk_forward_standard": {
            "oos_cagr": round(wf_std.oos_metrics.cagr, 4),
            "oos_volatility": round(wf_std.oos_metrics.annual_volatility, 4),
            "oos_sharpe": round(wf_std.oos_metrics.sharpe, 3),
            "oos_max_drawdown": round(wf_std.oos_metrics.max_drawdown, 4),
            "oos_annual_turnover": round(wf_std.oos_annual_turnover, 2),
            "folds": [f.to_dict() for f in wf_std.folds],
        },
        "walk_forward_multi_regime": {
            "oos_cagr": round(wf_reg.oos_metrics.cagr, 4),
            "oos_volatility": round(wf_reg.oos_metrics.annual_volatility, 4),
            "oos_sharpe": round(wf_reg.oos_metrics.sharpe, 3),
            "oos_max_drawdown": round(wf_reg.oos_metrics.max_drawdown, 4),
            "oos_annual_turnover": round(wf_reg.oos_annual_turnover, 2),
            "folds": [f.to_dict() for f in wf_reg.folds],
        },
        "parameter_stability_standard": stability_std,
        "parameter_stability_multi_regime": stability_reg,
        "multi_seed_6_summary": multi_seed,
    }


if __name__ == "__main__":
    comparison = run_week01_comparison()
    comp_path = Path("reports/week01_comparison.json")
    comp_path.parent.mkdir(parents=True, exist_ok=True)
    comp_path.write_text(json.dumps(comparison, indent=2), encoding="utf-8")

    refinement = run_week01_refinement_study()
    ref_path = Path("reports/week01_refinement_report.json")
    ref_path.write_text(json.dumps(refinement, indent=2), encoding="utf-8")

    print("Saved reports/week01_comparison.json and reports/week01_refinement_report.json")
    print(json.dumps(comparison, indent=2))
