# ruff: noqa: E501
"""Week 04 benchmark, refinement ablation, cost sweep, walk-forward validation, and SVG chart."""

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
from quantforge.data.regimes import DEFAULT_REGIMES, build_multi_regime_prices
from quantforge.data.synthetic import MarketConfig, generate_correlated_market
from quantforge.risk.metrics import compute_risk_metrics
from quantforge.strategies.benchmark import BuyAndHoldBenchmark
from quantforge.strategies.composite import CompositeStrategy
from quantforge.strategies.week01_momentum import CrossSectionalMomentum
from quantforge.strategies.week02_pairs import CointegratedPairsTrading
from quantforge.strategies.week03_tsmom import TimeSeriesMomentum
from quantforge.strategies.week04_hrp import HierarchicalRiskParityStrategy


def compute_beta_and_corr(strategy_ret: np.ndarray, bench_ret: np.ndarray) -> tuple[float, float]:
    """Return (beta, pearson_corr) of strategy returns relative to benchmark."""
    var_b = float(np.var(bench_ret, ddof=1))
    if var_b <= 1e-12:
        return 0.0, 0.0
    cov = float(np.cov(strategy_ret, bench_ret, ddof=1)[0, 1])
    beta = cov / var_b
    corr = float(np.corrcoef(strategy_ret, bench_ret)[0, 1])
    return beta, corr


def make_baseline_hrp() -> HierarchicalRiskParityStrategy:
    return HierarchicalRiskParityStrategy(
        cov_lookback=126,
        cov_method="sample",
        linkage_method="single",
        rebalance_every=21,
        regime_filter=False,
        max_leverage=1.0,
        name="week04_hrp_baseline",
    )


def make_refined_hrp() -> HierarchicalRiskParityStrategy:
    return HierarchicalRiskParityStrategy(
        cov_lookback=126,
        cov_method="ledoit_wolf",
        linkage_method="ward",
        rebalance_every=5,
        max_asset_weight=0.12,
        min_weight_change=0.005,
        regime_filter=True,
        regime_short_vol_lookback=21,
        regime_long_vol_lookback=126,
        regime_vol_ratio_threshold=1.15,
        regime_vol_ratio_span=0.50,
        regime_corr_lookback=42,
        regime_high_corr=0.45,
        regime_high_vol=0.18,
        regime_min_exposure=0.20,
        regime_guard_drop=0.10,
        target_vol=0.08,
        vol_scale_lookback=21,
        max_leverage=1.0,
        max_drawdown_limit=-0.06,
        drawdown_scale=0.50,
        name="week04_hrp_refined",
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


def make_week02_refined() -> CointegratedPairsTrading:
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


def make_week03_refined() -> TimeSeriesMomentum:
    return TimeSeriesMomentum(
        lookback_days=(42, 84, 126),
        horizon_weights=(0.30, 0.35, 0.35),
        skip_days=1,
        vol_lookback=40,
        vol_ewma=True,
        asset_vol_target=0.15,
        continuous_signal=True,
        signal_scale=1.0,
        entry_threshold=0.25,
        exit_threshold=0.10,
        rebalance_every=5,
        min_weight_change=0.01,
        target_vol=0.08,
        vol_scale_lookback=21,
        max_leverage=1.5,
        max_drawdown_limit=-0.06,
        drawdown_scale=0.50,
        name="week03_tsmom_refined",
    )


def make_w01_w04_blend() -> CompositeStrategy:
    return CompositeStrategy(
        strategies=[make_week01_refined(), make_refined_hrp()],
        sleeve_weights=[0.50, 0.50],
        name="w01_w04_mom_hrp_blend",
    )


def make_all_weather_4_sleeve() -> CompositeStrategy:
    return CompositeStrategy(
        strategies=[
            make_week01_refined(),
            make_week02_refined(),
            make_week03_refined(),
            make_refined_hrp(),
        ],
        sleeve_weights=[0.20, 0.40, 0.20, 0.20],
        name="all_weather_4_sleeve",
    )


def _summarize_panel(prices: pd.DataFrame, active_start: int = 127) -> dict[str, dict]:
    engine = BacktestEngine(BacktestConfig(cost_bps=5.0, slippage_bps=2.0))
    bench: BacktestResult = engine.run(prices, BuyAndHoldBenchmark())
    w01: BacktestResult = engine.run(prices, make_week01_refined())
    w02: BacktestResult = engine.run(prices, make_week02_refined())
    w03: BacktestResult = engine.run(prices, make_week03_refined())
    base: BacktestResult = engine.run(prices, make_baseline_hrp())
    ref: BacktestResult = engine.run(prices, make_refined_hrp())
    mom_hrp: BacktestResult = engine.run(prices, make_w01_w04_blend())
    all_weather4: BacktestResult = engine.run(prices, make_all_weather_4_sleeve())

    sl = slice(active_start, None)
    b_ret = bench.net_returns.iloc[sl].to_numpy()
    w01_ret = w01.net_returns.iloc[sl].to_numpy()

    def _entry(res: BacktestResult, include_w01_corr: bool = False) -> dict:
        r_arr = res.net_returns.iloc[sl].to_numpy()
        beta, corr = compute_beta_and_corr(r_arr, b_ret)
        out = {
            **res.summary(),
            "beta_vs_bench": round(beta, 3),
            "corr_vs_bench": round(corr, 3),
        }
        if include_w01_corr:
            _, c_w01 = compute_beta_and_corr(r_arr, w01_ret)
            out["corr_vs_week01"] = round(c_w01, 3)
        return out

    return {
        "benchmark": {**bench.summary(), "beta_vs_bench": 1.0, "corr_vs_bench": 1.0},
        "week01_momentum_refined": _entry(w01),
        "week02_pairs_refined": _entry(w02),
        "week03_tsmom_refined": _entry(w03),
        "week04_hrp_baseline": _entry(base, include_w01_corr=True),
        "week04_hrp_refined": _entry(ref, include_w01_corr=True),
        "w01_w04_mom_hrp_blend": _entry(mom_hrp),
        "all_weather_4_sleeve": _entry(all_weather4),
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


def write_week04_equity_svg(
    bench_eq: pd.Series,
    base_eq: pd.Series,
    refined_eq: pd.Series,
    all_weather_eq: pd.Series,
    out_path: Path,
) -> None:
    """Render dark-theme SVG equity curve on the 3-year multi-regime stress panel."""
    w, h = 860, 340
    pad_l, pad_r, pad_t, pad_b = 58, 24, 52, 46
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b

    n = len(bench_eq)
    all_vals = np.concatenate(
        [
            bench_eq.to_numpy(),
            base_eq.to_numpy(),
            refined_eq.to_numpy(),
            all_weather_eq.to_numpy(),
        ]
    )
    ymin = float(min(all_vals.min(), 0.72)) * 0.96
    ymax = float(max(all_vals.max(), 1.15)) * 1.04

    def sx(i: int) -> float:
        return pad_l + (i / max(1, n - 1)) * plot_w

    def sy(v: float) -> float:
        return pad_t + (1.0 - (v - ymin) / max(1e-9, ymax - ymin)) * plot_h

    idxs = list(range(0, n, 2))
    if idxs[-1] != n - 1:
        idxs.append(n - 1)

    xs = [sx(i) for i in idxs]
    bench_ys = [sy(float(bench_eq.iloc[i])) for i in idxs]
    base_ys = [sy(float(base_eq.iloc[i])) for i in idxs]
    ref_ys = [sy(float(refined_eq.iloc[i])) for i in idxs]
    aw_ys = [sy(float(all_weather_eq.iloc[i])) for i in idxs]

    y1_end = sx(252)
    y2_end = sx(504)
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
  <rect x="{pad_l}" y="{pad_t}" width="{y1_end - pad_l:.1f}" height="{plot_h}" fill="#238636" fill-opacity="0.07" />
  <rect x="{y1_end:.1f}" y="{pad_t}" width="{y2_end - y1_end:.1f}" height="{plot_h}" fill="#f85149" fill-opacity="0.08" />
  <rect x="{y2_end:.1f}" y="{pad_t}" width="{(w - pad_r) - y2_end:.1f}" height="{plot_h}" fill="#58a6ff" fill-opacity="0.07" />

  <text x="{pad_l}" y="24" fill="#e6edf3" font-size="15" font-weight="600">QuantForge Week 04: Hierarchical Risk Parity + Macro Vol Regime Filter (7 bps Friction)</text>
  <rect x="{pad_l}" y="34" width="12" height="4" rx="2" fill="#3fb950" />
  <text x="{pad_l + 17}" y="40" fill="#7ee787" font-size="11">W04 HRP + Regime Filter</text>
  <rect x="{pad_l + 170}" y="34" width="12" height="4" rx="2" fill="#a371f7" />
  <text x="{pad_l + 187}" y="40" fill="#d2a8ff" font-size="11">4-Sleeve All-Weather</text>
  <rect x="{pad_l + 325}" y="34" width="12" height="4" rx="2" fill="#d29922" />
  <text x="{pad_l + 342}" y="40" fill="#d29922" font-size="11">W04 Pure HRP Baseline</text>
  <rect x="{pad_l + 495}" y="34" width="12" height="4" rx="2" fill="#8b949e" />
  <text x="{pad_l + 512}" y="40" fill="#8b949e" font-size="11">S&amp;P Buy &amp; Hold</text>

  {"".join(grid_lines)}
  <line x1="{pad_l}" y1="{y_100:.1f}" x2="{w - pad_r}" y2="{y_100:.1f}" stroke="#484f58" stroke-width="1.2" />

  {_svg_polyline(xs, bench_ys, "#8b949e", 2.0)}
  {_svg_polyline(xs, base_ys, "#d29922", 2.0, dashed=True)}
  {_svg_polyline(xs, aw_ys, "#a371f7", 2.4)}
  {_svg_polyline(xs, ref_ys, "#3fb950", 2.7)}

  <text x="{(pad_l + y1_end) / 2:.1f}" y="{h - 14}" fill="#7ee787" font-size="11" text-anchor="middle">Year 1: Bull Rally</text>
  <text x="{(y1_end + y2_end) / 2:.1f}" y="{h - 14}" fill="#ffa198" font-size="11" text-anchor="middle">Year 2: Rate-Hike Bear + Flash Crash</text>
  <text x="{(y2_end + w - pad_r) / 2:.1f}" y="{h - 14}" fill="#79c0ff" font-size="11" text-anchor="middle">Year 3: Dispersion + V-Reversal</text>
</svg>
"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(svg, encoding="utf-8")


def run_week04_study() -> tuple[dict, dict]:
    reg_prices, bounds = build_multi_regime_prices(n_assets=20, seed=42)
    std_prices = generate_correlated_market(MarketConfig(n_assets=20, n_days=756, seed=42)).prices
    coint_prices = generate_cointegrated_market(CointegratedMarketConfig(seed=42)).prices

    comparison = {
        "multi_regime_benchmark": _summarize_panel(reg_prices, active_start=127),
        "standard_gbm_benchmark": _summarize_panel(std_prices, active_start=127),
        "cointegrated_benchmark": _summarize_panel(coint_prices, active_start=253),
    }

    engine = BacktestEngine(BacktestConfig(cost_bps=5.0, slippage_bps=2.0))
    base = make_baseline_hrp()
    refined = make_refined_hrp()
    aw4 = make_all_weather_4_sleeve()

    bench_reg = engine.run(reg_prices, BuyAndHoldBenchmark())
    base_reg = engine.run(reg_prices, base)
    ref_reg = engine.run(reg_prices, refined)
    aw4_reg = engine.run(reg_prices, aw4)

    regime_breakdown = []
    for spec in DEFAULT_REGIMES:
        s, e = bounds[spec.key]
        mb_h = compute_risk_metrics(bench_reg.net_returns.iloc[s:e])
        m0 = compute_risk_metrics(base_reg.net_returns.iloc[s:e])
        m1 = compute_risk_metrics(ref_reg.net_returns.iloc[s:e])
        m2 = compute_risk_metrics(aw4_reg.net_returns.iloc[s:e])
        regime_breakdown.append(
            {
                "key": spec.key,
                "label": spec.label,
                "bench_cagr": round(mb_h.cagr, 4),
                "bench_max_dd": round(mb_h.max_drawdown, 4),
                "base_cagr": round(m0.cagr, 4),
                "base_sharpe": round(m0.sharpe, 3),
                "base_max_dd": round(m0.max_drawdown, 4),
                "refined_cagr": round(m1.cagr, 4),
                "refined_sharpe": round(m1.sharpe, 3),
                "refined_max_dd": round(m1.max_drawdown, 4),
                "aw4_cagr": round(m2.cagr, 4),
                "aw4_sharpe": round(m2.sharpe, 3),
                "aw4_max_dd": round(m2.max_drawdown, 4),
            }
        )

    cost_pairs = [
        (0.0, 0.0),
        (2.0, 0.0),
        (3.0, 2.0),
        (5.0, 2.0),
        (10.0, 5.0),
        (15.0, 10.0),
        (30.0, 20.0),
    ]
    reg_sweep = [
        r.to_dict()
        for r in run_cost_sensitivity_sweep(
            reg_prices, {"baseline": base, "refined": refined}, cost_pairs
        )
    ]
    std_sweep = [
        r.to_dict()
        for r in run_cost_sensitivity_sweep(
            std_prices, {"baseline": base, "refined": refined}, cost_pairs
        )
    ]

    breakeven = {
        "multi_regime_baseline_bps": estimate_breakeven_total_bps(reg_prices, base),
        "multi_regime_refined_bps": round(
            estimate_breakeven_total_bps(reg_prices, refined) or 0.0, 2
        ),
        "standard_gbm_baseline_bps": estimate_breakeven_total_bps(std_prices, base),
        "standard_gbm_refined_bps": estimate_breakeven_total_bps(std_prices, refined),
    }

    wf_grid = [
        {"linkage_method": lm, "regime_high_corr": hc}
        for lm in ["single", "ward"]
        for hc in [0.40, 0.45, 0.50]
    ]

    def factory(p: dict) -> HierarchicalRiskParityStrategy:
        return HierarchicalRiskParityStrategy(
            cov_lookback=126,
            cov_method="ledoit_wolf",
            rebalance_every=5,
            max_asset_weight=0.12,
            min_weight_change=0.005,
            regime_filter=True,
            regime_short_vol_lookback=21,
            regime_long_vol_lookback=126,
            regime_vol_ratio_threshold=1.15,
            regime_vol_ratio_span=0.50,
            regime_corr_lookback=42,
            regime_high_vol=0.18,
            regime_min_exposure=0.20,
            regime_guard_drop=0.10,
            target_vol=0.08,
            vol_scale_lookback=21,
            max_leverage=1.0,
            max_drawdown_limit=-0.06,
            drawdown_scale=0.50,
            **p,
        )

    wf_reg = walk_forward_validate(
        reg_prices,
        wf_grid,
        factory,
        initial_train_bars=252,
        test_bars=100,
        warmup_bars=130,
    )
    stability_reg = parameter_stability_grid(reg_prices, wf_grid, factory, warmup_bars=126)

    seeds = [7, 19, 42, 99, 123, 2026]
    multi_seed = {}
    for label, strat in [("multi_regime_baseline", base), ("multi_regime_refined", refined)]:
        runs = [engine.run(build_multi_regime_prices(n_assets=20, seed=sd)[0], strat) for sd in seeds]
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
        "regime_breakdown": regime_breakdown,
        "breakeven_total_bps": breakeven,
        "cost_sweep_multi_regime": reg_sweep,
        "cost_sweep_standard_gbm": std_sweep,
        "walk_forward_multi_regime": {
            "oos_cagr": round(wf_reg.oos_metrics.cagr, 4),
            "oos_volatility": round(wf_reg.oos_metrics.annual_volatility, 4),
            "oos_sharpe": round(wf_reg.oos_metrics.sharpe, 3),
            "oos_max_drawdown": round(wf_reg.oos_metrics.max_drawdown, 4),
            "oos_annual_turnover": round(wf_reg.oos_annual_turnover, 2),
            "folds": [f.to_dict() for f in wf_reg.folds],
        },
        "parameter_stability_multi_regime": stability_reg,
        "multi_seed_6_summary": multi_seed,
    }

    write_week04_equity_svg(
        bench_reg.equity_curve,
        base_reg.equity_curve,
        ref_reg.equity_curve,
        aw4_reg.equity_curve,
        Path("assets/week04_hrp_equity.svg"),
    )

    return comparison, refinement


if __name__ == "__main__":
    comp, ref = run_week04_study()
    Path("reports").mkdir(parents=True, exist_ok=True)
    Path("reports/week04_comparison.json").write_text(json.dumps(comp, indent=2), encoding="utf-8")
    Path("reports/week04_refinement_report.json").write_text(
        json.dumps(ref, indent=2), encoding="utf-8"
    )
    print(
        "Saved reports/week04_comparison.json, reports/week04_refinement_report.json, and assets/week04_hrp_equity.svg"
    )
    print(json.dumps(comp, indent=2))
