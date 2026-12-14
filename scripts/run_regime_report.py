# ruff: noqa: E501
"""Multi-year regime & stress-event benchmark runner + crisp SVG chart generator.

Evaluates QuantForge strategies vs. S&P-style Buy-and-Hold across distinct
market years and macro stress events, writes `reports/regime_results.json`,
and generates vector SVG charts in `assets/` for GitHub README rendering.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from quantforge.backtest.engine import BacktestConfig, BacktestEngine
from quantforge.data.regimes import DEFAULT_REGIMES, build_multi_regime_prices
from quantforge.data.synthetic import MarketConfig, generate_correlated_market
from quantforge.risk.metrics import compute_risk_metrics
from quantforge.strategies.benchmark import BuyAndHoldBenchmark
from quantforge.strategies.week01_momentum import CrossSectionalMomentum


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


def write_equity_curve_svg(
    bench_eq: pd.Series,
    base_eq: pd.Series,
    refined_eq: pd.Series,
    out_path: Path,
) -> None:
    """Render a clean, self-contained SVG equity curve with regime shading."""
    w, h = 860, 340
    pad_l, pad_r, pad_t, pad_b = 58, 24, 46, 46
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b

    n = len(bench_eq)
    all_vals = np.concatenate([bench_eq.to_numpy(), base_eq.to_numpy(), refined_eq.to_numpy()])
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
    refined_ys = [sy(float(refined_eq.iloc[i])) for i in idxs]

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
  <!-- Regime Background Bands -->
  <rect x="{pad_l}" y="{pad_t}" width="{y1_end - pad_l:.1f}" height="{plot_h}" fill="#238636" fill-opacity="0.07" />
  <rect x="{y1_end:.1f}" y="{pad_t}" width="{y2_end - y1_end:.1f}" height="{plot_h}" fill="#f85149" fill-opacity="0.08" />
  <rect x="{y2_end:.1f}" y="{pad_t}" width="{(w - pad_r) - y2_end:.1f}" height="{plot_h}" fill="#58a6ff" fill-opacity="0.07" />

  <!-- Title & Legend -->
  <text x="{pad_l}" y="26" fill="#e6edf3" font-size="15" font-weight="600">QuantForge Week 01: Cumulative Return Across 3 Market Regimes</text>
  <rect x="{w - 430}" y="14" width="12" height="4" rx="2" fill="#3fb950" />
  <text x="{w - 413}" y="20" fill="#e6edf3" font-size="11">W01 Refined</text>
  <rect x="{w - 320}" y="14" width="12" height="4" rx="2" fill="#d29922" />
  <text x="{w - 303}" y="20" fill="#d29922" font-size="11">W01 Baseline</text>
  <rect x="{w - 205}" y="14" width="12" height="4" rx="2" fill="#8b949e" />
  <text x="{w - 188}" y="20" fill="#8b949e" font-size="11">S&amp;P Buy &amp; Hold</text>

  <!-- Grid -->
  {"".join(grid_lines)}
  <line x1="{pad_l}" y1="{y_100:.1f}" x2="{w - pad_r}" y2="{y_100:.1f}" stroke="#484f58" stroke-width="1.2" />

  <!-- Curves -->
  {_svg_polyline(xs, bench_ys, "#8b949e", 2.0)}
  {_svg_polyline(xs, base_ys, "#d29922", 2.0, dashed=True)}
  {_svg_polyline(xs, refined_ys, "#3fb950", 2.7)}

  <!-- Regime Labels -->
  <text x="{(pad_l + y1_end) / 2:.1f}" y="{h - 16}" fill="#7ee787" font-size="11" text-anchor="middle">Year 1: Bull Rally</text>
  <text x="{(y1_end + y2_end) / 2:.1f}" y="{h - 16}" fill="#ffa198" font-size="11" text-anchor="middle">Year 2: Rate-Hike Bear + Flash Crash</text>
  <text x="{(y2_end + w - pad_r) / 2:.1f}" y="{h - 16}" fill="#79c0ff" font-size="11" text-anchor="middle">Year 3: Dispersion + V-Reversal</text>
</svg>
"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(svg, encoding="utf-8")


def write_regime_bars_svg(rows: list[dict], out_path: Path) -> None:
    """Render a side-by-side Max Drawdown comparison bar chart across regimes."""
    w, h = 860, 260
    pad_l, pad_r, pad_t, pad_b = 58, 24, 48, 52
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b

    max_dd_abs = max(
        max(abs(r["bench_max_dd"]), abs(r["base_max_dd"]), abs(r["refined_max_dd"]))
        for r in rows
    )
    scale_max = max(0.15, max_dd_abs * 1.18)

    group_w = plot_w / len(rows)
    bar_w = min(38.0, group_w * 0.22)
    bars_svg = []

    for i, row in enumerate(rows):
        cx = pad_l + (i + 0.5) * group_w
        b_h = (abs(row["bench_max_dd"]) / scale_max) * plot_h
        m0_h = (abs(row["base_max_dd"]) / scale_max) * plot_h
        m1_h = (abs(row["refined_max_dd"]) / scale_max) * plot_h

        bx = cx - 1.5 * bar_w - 5
        m0x = cx - 0.5 * bar_w
        m1x = cx + 0.5 * bar_w + 5

        by = pad_t + plot_h - b_h
        m0y = pad_t + plot_h - m0_h
        m1y = pad_t + plot_h - m1_h

        bars_svg.append(
            f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{b_h:.1f}" rx="4" fill="#8b949e" />'
            f'<text x="{bx + bar_w / 2:.1f}" y="{by - 6:.1f}" fill="#c9d1d9" font-size="10.5" text-anchor="middle">{row["bench_max_dd"] * 100:.1f}%</text>'
            f'<rect x="{m0x:.1f}" y="{m0y:.1f}" width="{bar_w:.1f}" height="{m0_h:.1f}" rx="4" fill="#d29922" />'
            f'<text x="{m0x + bar_w / 2:.1f}" y="{m0y - 6:.1f}" fill="#e3b341" font-size="10.5" text-anchor="middle">{row["base_max_dd"] * 100:.1f}%</text>'
            f'<rect x="{m1x:.1f}" y="{m1y:.1f}" width="{bar_w:.1f}" height="{m1_h:.1f}" rx="4" fill="#3fb950" />'
            f'<text x="{m1x + bar_w / 2:.1f}" y="{m1y - 6:.1f}" fill="#7ee787" font-size="10.5" text-anchor="middle">{row["refined_max_dd"] * 100:.1f}%</text>'
            f'<text x="{cx:.1f}" y="{h - 24}" fill="#e6edf3" font-size="11" text-anchor="middle">{row["short_label"]}</text>'
        )

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" font-family="-apple-system,BlinkMacSystemFont,Segoe UI,Helvetica,Arial,sans-serif">
  <rect width="{w}" height="{h}" rx="10" fill="#0d1117" />
  <text x="{pad_l}" y="28" fill="#e6edf3" font-size="15" font-weight="600">Max Drawdown by Market Regime (Lower Bar = Better Protection)</text>
  <rect x="{w - 430}" y="16" width="12" height="10" rx="2" fill="#3fb950" />
  <text x="{w - 413}" y="25" fill="#e6edf3" font-size="11">W01 Refined</text>
  <rect x="{w - 320}" y="16" width="12" height="10" rx="2" fill="#d29922" />
  <text x="{w - 303}" y="25" fill="#d29922" font-size="11">W01 Baseline</text>
  <rect x="{w - 205}" y="16" width="12" height="10" rx="2" fill="#8b949e" />
  <text x="{w - 188}" y="25" fill="#8b949e" font-size="11">S&amp;P Buy &amp; Hold</text>
  <line x1="{pad_l}" y1="{pad_t + plot_h}" x2="{w - pad_r}" y2="{pad_t + plot_h}" stroke="#30363d" stroke-width="1.2" />
  {"".join(bars_svg)}
</svg>
"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(svg, encoding="utf-8")


def main() -> None:
    prices, boundaries = build_multi_regime_prices(n_assets=20, seed=42)
    engine = BacktestEngine(BacktestConfig(cost_bps=5.0, slippage_bps=2.0))

    bench = engine.run(prices, BuyAndHoldBenchmark())
    base_mom = engine.run(
        prices,
        CrossSectionalMomentum(
            lookback_days=126, skip_days=21, top_k=5, name="week01_cross_sectional_momentum"
        ),
    )
    refined_mom = engine.run(
        prices,
        CrossSectionalMomentum(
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
        ),
    )

    regime_rows = []
    short_labels = {
        "y1_bull": "Year 1: Bull Rally",
        "y2_bear": "Year 2: Bear + Crash",
        "y3_recovery": "Year 3: Dispersion",
    }

    for spec in DEFAULT_REGIMES:
        start, end = boundaries[spec.key]
        b_m = compute_risk_metrics(bench.net_returns.iloc[start:end])
        m0_m = compute_risk_metrics(base_mom.net_returns.iloc[start:end])
        m1_m = compute_risk_metrics(refined_mom.net_returns.iloc[start:end])
        b_ret = float((1.0 + bench.net_returns.iloc[start:end]).prod() - 1.0)
        m0_ret = float((1.0 + base_mom.net_returns.iloc[start:end]).prod() - 1.0)
        m1_ret = float((1.0 + refined_mom.net_returns.iloc[start:end]).prod() - 1.0)
        regime_rows.append(
            {
                "key": spec.key,
                "label": spec.label,
                "short_label": short_labels[spec.key],
                "period_tag": spec.period_tag,
                "bench_return": round(b_ret, 4),
                "base_return": round(m0_ret, 4),
                "refined_return": round(m1_ret, 4),
                "bench_sharpe": round(b_m.sharpe, 3),
                "base_sharpe": round(m0_m.sharpe, 3),
                "refined_sharpe": round(m1_m.sharpe, 3),
                "bench_max_dd": round(b_m.max_drawdown, 4),
                "base_max_dd": round(m0_m.max_drawdown, 4),
                "refined_max_dd": round(m1_m.max_drawdown, 4),
            }
        )

    base_market = generate_correlated_market(MarketConfig(n_assets=20, n_days=756, seed=42))
    std_bench = engine.run(base_market.prices, BuyAndHoldBenchmark())
    std_base = engine.run(
        base_market.prices,
        CrossSectionalMomentum(
            lookback_days=126, skip_days=21, top_k=5, name="week01_cross_sectional_momentum"
        ),
    )
    std_refined = engine.run(
        base_market.prices,
        CrossSectionalMomentum(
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
        ),
    )

    payload = {
        "multi_regime_overall": {
            "benchmark": bench.summary(),
            "week01_momentum_baseline": base_mom.summary(),
            "week01_momentum_refined": refined_mom.summary(),
        },
        "by_regime": regime_rows,
        "standard_benchmark": {
            "benchmark": std_bench.summary(),
            "week01_momentum_baseline": std_base.summary(),
            "week01_momentum_refined": std_refined.summary(),
        },
    }

    Path("reports").mkdir(exist_ok=True)
    Path("reports/regime_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    write_equity_curve_svg(
        bench.equity_curve,
        base_mom.equity_curve,
        refined_mom.equity_curve,
        Path("assets/equity_curve.svg"),
    )
    write_regime_bars_svg(regime_rows, Path("assets/regime_comparison.svg"))
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
