# ruff: noqa: E501
"""Week 02 benchmark, refinement ablation, cost sweep, walk-forward validation, and SVG chart."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from quantforge.backtest.engine import BacktestConfig, BacktestEngine, BacktestResult
from quantforge.backtest.validation import (
    estimate_breakeven_total_bps,
    parameter_stability_grid,
    run_cost_sensitivity_sweep,
    walk_forward_validate,
)
from quantforge.data.cointegrated import CointegratedMarketConfig, generate_cointegrated_market
from quantforge.data.regimes import build_multi_regime_prices
from quantforge.data.synthetic import MarketConfig, generate_correlated_market
from quantforge.strategies.benchmark import BuyAndHoldBenchmark
from quantforge.strategies.composite import CompositeStrategy
from quantforge.strategies.week01_momentum import CrossSectionalMomentum
from quantforge.strategies.week02_pairs import CointegratedPairsTrading


def compute_beta_and_corr(strategy_ret: np.ndarray, bench_ret: np.ndarray) -> tuple[float, float]:
    """Return (beta, pearson_corr) of strategy returns relative to benchmark."""
    var_b = float(np.var(bench_ret, ddof=1))
    if var_b <= 1e-12:
        return 0.0, 0.0
    cov = float(np.cov(strategy_ret, bench_ret, ddof=1)[0, 1])
    beta = cov / var_b
    corr = float(np.corrcoef(strategy_ret, bench_ret)[0, 1])
    return beta, corr


def make_baseline_pairs() -> CointegratedPairsTrading:
    return CointegratedPairsTrading(
        formation_window=126,
        formation_interval=21,
        zscore_window=21,
        p_value_threshold=0.05,
        adf_lags=1,
        entry_z=2.0,
        exit_z=0.5,
        max_pairs=5,
        name="week02_cointegrated_pairs",
    )


def make_refined_pairs() -> CointegratedPairsTrading:
    return CointegratedPairsTrading(
        formation_window=252,
        formation_interval=21,
        zscore_window=42,
        p_value_threshold=0.02,
        adf_lags=0,
        entry_z=1.75,
        exit_z=0.25,
        stop_z=3.75,
        max_pairs=6,
        min_half_life=2.0,
        max_half_life=20.0,
        allow_overlapping_assets=False,
        max_holding_days=35,
        independent_pair_sizing=True,
        max_pair_leverage=0.45,
        target_vol=0.06,
        max_leverage=1.5,
        max_drawdown_limit=-0.05,
        drawdown_scale=0.50,
        name="week02_pairs_refined",
    )


def make_week01_refined() -> CrossSectionalMomentum:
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


def make_orthogonal_blend() -> CompositeStrategy:
    return CompositeStrategy(
        strategies=[make_week01_refined(), make_refined_pairs()],
        sleeve_weights=[0.5, 0.5],
        name="w01_w02_orthogonal_blend",
    )


def _summarize_panel(prices: pd.DataFrame, active_start: int = 253) -> dict[str, dict]:
    engine = BacktestEngine(BacktestConfig(cost_bps=5.0, slippage_bps=2.0))
    bench: BacktestResult = engine.run(prices, BuyAndHoldBenchmark())
    w01: BacktestResult = engine.run(prices, make_week01_refined())
    base: BacktestResult = engine.run(prices, make_baseline_pairs())
    ref: BacktestResult = engine.run(prices, make_refined_pairs())
    blend: BacktestResult = engine.run(prices, make_orthogonal_blend())

    sl = slice(active_start, None)
    b_ret = bench.net_returns.iloc[sl].to_numpy()
    w01_ret = w01.net_returns.iloc[sl].to_numpy()
    base_beta, base_corr = compute_beta_and_corr(base.net_returns.iloc[sl].to_numpy(), b_ret)
    ref_beta, ref_corr = compute_beta_and_corr(ref.net_returns.iloc[sl].to_numpy(), b_ret)
    _, corr_vs_w01 = compute_beta_and_corr(ref.net_returns.iloc[sl].to_numpy(), w01_ret)
    w01_beta, w01_corr = compute_beta_and_corr(w01_ret, b_ret)
    blend_beta, blend_corr = compute_beta_and_corr(blend.net_returns.iloc[sl].to_numpy(), b_ret)

    return {
        "benchmark": {**bench.summary(), "beta_vs_bench": 1.0, "corr_vs_bench": 1.0},
        "week01_momentum_refined": {
            **w01.summary(),
            "beta_vs_bench": round(w01_beta, 3),
            "corr_vs_bench": round(w01_corr, 3),
        },
        "week02_pairs_baseline": {
            **base.summary(),
            "beta_vs_bench": round(base_beta, 3),
            "corr_vs_bench": round(base_corr, 3),
        },
        "week02_pairs_refined": {
            **ref.summary(),
            "beta_vs_bench": round(ref_beta, 3),
            "corr_vs_bench": round(ref_corr, 3),
            "corr_vs_week01": round(corr_vs_w01, 3),
        },
        "w01_w02_orthogonal_blend": {
            **blend.summary(),
            "beta_vs_bench": round(blend_beta, 3),
            "corr_vs_bench": round(blend_corr, 3),
        },
    }


def _svg_polyline(
    xs: list[float],
    ys: list[float],
    color: str,
    width: float = 2.4,
    dashed: bool = False,
) -> str:
    pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys, strict=True))
    dash_attr = ' stroke-dasharray="5,4"' if dashed else ""
    return f'<polyline fill="none" stroke="{color}" stroke-width="{width}"{dash_attr} points="{pts}" />'


def write_week02_equity_svg(
    bench_eq: pd.Series,
    w01_eq: pd.Series,
    base_eq: pd.Series,
    refined_eq: pd.Series,
    out_path: Path,
) -> None:
    """Render clean dark-theme SVG equity curve on the 3-year cointegrated market panel."""
    w, h = 860, 340
    pad_l, pad_r, pad_t, pad_b = 58, 24, 50, 44
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b

    n = len(bench_eq)
    all_vals = np.concatenate(
        [bench_eq.to_numpy(), w01_eq.to_numpy(), base_eq.to_numpy(), refined_eq.to_numpy()]
    )
    ymin = float(min(all_vals.min(), 0.85)) * 0.97
    ymax = float(max(all_vals.max(), 1.18)) * 1.03

    def sx(i: int) -> float:
        return pad_l + (i / max(1, n - 1)) * plot_w

    def sy(v: float) -> float:
        return pad_t + (1.0 - (v - ymin) / max(1e-9, ymax - ymin)) * plot_h

    idxs = list(range(0, n, 2))
    if idxs[-1] != n - 1:
        idxs.append(n - 1)

    xs = [sx(i) for i in idxs]
    bench_ys = [sy(float(bench_eq.iloc[i])) for i in idxs]
    w01_ys = [sy(float(w01_eq.iloc[i])) for i in idxs]
    base_ys = [sy(float(base_eq.iloc[i])) for i in idxs]
    ref_ys = [sy(float(refined_eq.iloc[i])) for i in idxs]

    warmup_end = sx(252)
    y_100 = sy(1.0)

    grid_lines = []
    for tick in np.linspace(ymin, ymax, 5):
        ty = sy(float(tick))
        pct = (float(tick) - 1.0) * 100.0
        grid_lines.append(
            f'<line x1="{pad_l}" y1="{ty:.1f}" x2="{w - pad_r}" y2="{ty:.1f}" '
            f'stroke="#30363d" stroke-dasharray="3,4" stroke-width="1" />'
            f'<text x="{pad_l - 8}" y="{ty + 4:.1f}" fill="#8b949e" font-size="11" '
            f'text-anchor="end">{pct:+.0f}%</text>'
        )

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" font-family="-apple-system,BlinkMacSystemFont,Segoe UI,Helvetica,Arial,sans-serif">
  <rect width="{w}" height="{h}" rx="10" fill="#0d1117" />
  <rect x="{pad_l}" y="{pad_t}" width="{warmup_end - pad_l:.1f}" height="{plot_h}" fill="#8b949e" fill-opacity="0.06" />
  <rect x="{warmup_end:.1f}" y="{pad_t}" width="{(w - pad_r) - warmup_end:.1f}" height="{plot_h}" fill="#58a6ff" fill-opacity="0.05" />

  <text x="{pad_l}" y="26" fill="#e6edf3" font-size="15" font-weight="600">QuantForge Week 02: Cointegrated Pairs Trading (3-Year Panel, 7 bps Friction)</text>
  <rect x="{w - 490}" y="34" width="12" height="4" rx="2" fill="#58a6ff" />
  <text x="{w - 473}" y="40" fill="#79c0ff" font-size="11">W02 Refined</text>
  <rect x="{w - 375}" y="34" width="12" height="4" rx="2" fill="#d29922" />
  <text x="{w - 358}" y="40" fill="#d29922" font-size="11">W02 Baseline</text>
  <rect x="{w - 255}" y="34" width="12" height="4" rx="2" fill="#3fb950" />
  <text x="{w - 238}" y="40" fill="#7ee787" font-size="11">W01 Refined</text>
  <rect x="{w - 140}" y="34" width="12" height="4" rx="2" fill="#8b949e" />
  <text x="{w - 123}" y="40" fill="#8b949e" font-size="11">Buy &amp; Hold</text>

  {"".join(grid_lines)}
  <line x1="{pad_l}" y1="{y_100:.1f}" x2="{w - pad_r}" y2="{y_100:.1f}" stroke="#484f58" stroke-width="1.2" />

  {_svg_polyline(xs, bench_ys, "#8b949e", 2.0)}
  {_svg_polyline(xs, w01_ys, "#3fb950", 1.9, dashed=True)}
  {_svg_polyline(xs, base_ys, "#d29922", 2.0, dashed=True)}
  {_svg_polyline(xs, ref_ys, "#58a6ff", 2.8)}

  <text x="{(pad_l + warmup_end) / 2:.1f}" y="{h - 14}" fill="#8b949e" font-size="11" text-anchor="middle">Year 1: Formation Window (252d)</text>
  <text x="{(warmup_end + w - pad_r) / 2:.1f}" y="{h - 14}" fill="#79c0ff" font-size="11" text-anchor="middle">Years 2–3: Live Causal Pairs Trading &amp; Monthly Re-Estimation</text>
</svg>
"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(svg, encoding="utf-8")


def run_week02_study() -> tuple[dict, dict]:
    coint_prices = generate_cointegrated_market(CointegratedMarketConfig(seed=42)).prices
    std_prices = generate_correlated_market(MarketConfig(n_assets=20, n_days=756, seed=42)).prices
    reg_prices, _ = build_multi_regime_prices(n_assets=20, seed=42)

    comparison = {
        "cointegrated_benchmark": _summarize_panel(coint_prices, active_start=253),
        "standard_gbm_benchmark": _summarize_panel(std_prices, active_start=253),
        "multi_regime_benchmark": _summarize_panel(reg_prices, active_start=253),
    }

    base = make_baseline_pairs()
    refined = make_refined_pairs()
    cost_pairs = [
        (0.0, 0.0),
        (2.0, 0.0),
        (3.0, 2.0),
        (5.0, 2.0),
        (10.0, 5.0),
        (15.0, 10.0),
        (30.0, 20.0),
    ]
    coint_sweep = [
        r.to_dict()
        for r in run_cost_sensitivity_sweep(
            coint_prices, {"baseline": base, "refined": refined}, cost_pairs
        )
    ]
    std_sweep = [
        r.to_dict()
        for r in run_cost_sensitivity_sweep(
            std_prices, {"baseline": base, "refined": refined}, cost_pairs
        )
    ]

    breakeven = {
        "cointegrated_baseline_bps": round(
            estimate_breakeven_total_bps(coint_prices, base) or 0.0, 2
        ),
        "cointegrated_refined_bps": round(
            estimate_breakeven_total_bps(coint_prices, refined) or 0.0, 2
        ),
        "standard_gbm_baseline_bps": estimate_breakeven_total_bps(std_prices, base),
        "standard_gbm_refined_bps": round(
            estimate_breakeven_total_bps(std_prices, refined) or 0.0, 2
        ),
    }

    wf_grid = [
        {"p_value_threshold": pv, "entry_z": ez}
        for pv in [0.01, 0.02, 0.05]
        for ez in [1.5, 1.75, 2.0]
    ]

    def factory(p: dict) -> CointegratedPairsTrading:
        return CointegratedPairsTrading(
            formation_window=252,
            formation_interval=21,
            zscore_window=42,
            adf_lags=0,
            exit_z=0.25,
            stop_z=3.75,
            max_pairs=6,
            min_half_life=2.0,
            max_half_life=20.0,
            allow_overlapping_assets=False,
            max_holding_days=35,
            independent_pair_sizing=True,
            max_pair_leverage=0.45,
            target_vol=0.06,
            max_leverage=1.5,
            max_drawdown_limit=-0.05,
            drawdown_scale=0.50,
            **p,
        )

    wf_coint = walk_forward_validate(
        coint_prices,
        wf_grid,
        factory,
        initial_train_bars=356,
        test_bars=100,
        warmup_bars=252,
    )
    stability_coint = parameter_stability_grid(coint_prices, wf_grid, factory, warmup_bars=252)

    seeds = [7, 19, 42, 99, 123, 2026]
    engine = BacktestEngine(BacktestConfig(cost_bps=5.0, slippage_bps=2.0))
    multi_seed = {}
    for label, strat in [("cointegrated_baseline", base), ("cointegrated_refined", refined)]:
        runs = [
            engine.run(generate_cointegrated_market(CointegratedMarketConfig(seed=sd)).prices, strat)
            for sd in seeds
        ]
        multi_seed[label] = {
            "mean_cagr": round(float(np.mean([r.metrics.cagr for r in runs])), 4),
            "mean_sharpe": round(float(np.mean([r.metrics.sharpe for r in runs])), 3),
            "mean_max_dd": round(float(np.mean([r.metrics.max_drawdown for r in runs])), 4),
            "mean_turnover": round(float(np.mean([r.annual_turnover for r in runs])), 2),
        }
    for label, strat in [("coint_break_baseline", base), ("coint_break_refined", refined)]:
        runs = [
            engine.run(
                generate_cointegrated_market(
                    CointegratedMarketConfig(seed=sd, break_pair_day=450)
                ).prices,
                strat,
            )
            for sd in seeds
        ]
        multi_seed[label] = {
            "mean_cagr": round(float(np.mean([r.metrics.cagr for r in runs])), 4),
            "mean_sharpe": round(float(np.mean([r.metrics.sharpe for r in runs])), 3),
            "mean_max_dd": round(float(np.mean([r.metrics.max_drawdown for r in runs])), 4),
            "mean_turnover": round(float(np.mean([r.annual_turnover for r in runs])), 2),
        }
    for label, strat in [("standard_gbm_baseline", base), ("standard_gbm_refined", refined)]:
        runs = [
            engine.run(
                generate_correlated_market(MarketConfig(n_assets=20, n_days=756, seed=sd)).prices,
                strat,
            )
            for sd in seeds
        ]
        multi_seed[label] = {
            "mean_cagr": round(float(np.mean([r.metrics.cagr for r in runs])), 4),
            "mean_sharpe": round(float(np.mean([r.metrics.sharpe for r in runs])), 3),
            "mean_max_dd": round(float(np.mean([r.metrics.max_drawdown for r in runs])), 4),
            "mean_turnover": round(float(np.mean([r.annual_turnover for r in runs])), 2),
        }

    refinement = {
        "breakeven_total_bps": breakeven,
        "cost_sweep_cointegrated": coint_sweep,
        "cost_sweep_standard_gbm": std_sweep,
        "walk_forward_cointegrated": {
            "oos_cagr": round(wf_coint.oos_metrics.cagr, 4),
            "oos_volatility": round(wf_coint.oos_metrics.annual_volatility, 4),
            "oos_sharpe": round(wf_coint.oos_metrics.sharpe, 3),
            "oos_max_drawdown": round(wf_coint.oos_metrics.max_drawdown, 4),
            "oos_annual_turnover": round(wf_coint.oos_annual_turnover, 2),
            "folds": [f.to_dict() for f in wf_coint.folds],
        },
        "parameter_stability_cointegrated": stability_coint,
        "multi_seed_6_summary": multi_seed,
    }

    bench_res = engine.run(coint_prices, BuyAndHoldBenchmark())
    w01_res = engine.run(coint_prices, make_week01_refined())
    base_res = engine.run(coint_prices, base)
    ref_res = engine.run(coint_prices, refined)
    write_week02_equity_svg(
        bench_res.equity_curve,
        w01_res.equity_curve,
        base_res.equity_curve,
        ref_res.equity_curve,
        Path("assets/week02_pairs_equity.svg"),
    )

    return comparison, refinement


if __name__ == "__main__":
    comp, ref = run_week02_study()
    Path("reports").mkdir(parents=True, exist_ok=True)
    Path("reports/week02_comparison.json").write_text(json.dumps(comp, indent=2), encoding="utf-8")
    Path("reports/week02_refinement_report.json").write_text(
        json.dumps(ref, indent=2), encoding="utf-8"
    )
    print("Saved reports/week02_comparison.json, reports/week02_refinement_report.json, and assets/week02_pairs_equity.svg")
    print(json.dumps(comp, indent=2))
