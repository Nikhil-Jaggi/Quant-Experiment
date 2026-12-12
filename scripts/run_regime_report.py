# ruff: noqa: E501
"""Multi-year regime & stress-event benchmark runner + crisp SVG chart generator.

Evaluates QuantForge strategies vs. S&P-style Buy-and-Hold across distinct
market years and macro stress events, writes `reports/regime_results.json`,
and generates vector SVG charts in `assets/` for GitHub README rendering.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from quantforge.backtest.engine import BacktestConfig, BacktestEngine
from quantforge.data.synthetic import MarketConfig, generate_correlated_market
from quantforge.risk.metrics import compute_risk_metrics
from quantforge.strategies.benchmark import BuyAndHoldBenchmark
from quantforge.strategies.week01_momentum import CrossSectionalMomentum


@dataclass(frozen=True)
class RegimeSpec:
    key: str
    label: str
    period_tag: str
    description: str
    n_days: int
    drift_mean: float
    drift_std: float
    vol_mean: float
    corr: float
    shock_day: int | None = None
    shock_return: float = 0.0
    reversal_shock: bool = False


REGIMES: list[RegimeSpec] = [
    RegimeSpec(
        key="y1_bull",
        label="Year 1 — Bull Expansion",
        period_tag="2023 (Low-Vol Rally)",
        description="Steady upward drift with moderate dispersion and low volatility.",
        n_days=252,
        drift_mean=0.18,
        drift_std=0.10,
        vol_mean=0.15,
        corr=0.30,
    ),
    RegimeSpec(
        key="y2_bear",
        label="Year 2 — Rate-Hike Bear Shock",
        period_tag="2024 (Inflation / High-Vol)",
        description="Negative equity drift, elevated volatility, and tighter cross-asset correlation.",
        n_days=252,
        drift_mean=-0.16,
        drift_std=0.12,
        vol_mean=0.28,
        corr=0.58,
        shock_day=95,
        shock_return=-0.09,
    ),
    RegimeSpec(
        key="y3_recovery",
        label="Year 3 — Dispersion Recovery",
        period_tag="2025 (Leader-Led Rebound)",
        description="Strong cross-sectional winner/laggard separation with moderate market growth.",
        n_days=252,
        drift_mean=0.12,
        drift_std=0.18,
        vol_mean=0.20,
        corr=0.35,
        shock_day=60,
        shock_return=0.06,
        reversal_shock=True,
    ),
]


def build_multi_regime_prices(n_assets: int = 20, seed: int = 42) -> tuple[pd.DataFrame, dict]:
    """Stitch 3 distinct yearly regimes (including stress events) into one continuous panel."""
    rng = np.random.default_rng(seed)
    dt = 1.0 / 252.0
    all_log_returns: list[np.ndarray] = []
    boundaries: dict[str, tuple[int, int]] = {}
    cursor = 0

    for spec in REGIMES:
        drifts = rng.normal(spec.drift_mean, spec.drift_std, size=n_assets)
        vols = np.clip(rng.normal(spec.vol_mean, 0.04, size=n_assets), 0.06, 0.70)
        mkt = rng.standard_normal(size=(spec.n_days, 1))
        idio = rng.standard_normal(size=(spec.n_days, n_assets))
        z = np.sqrt(spec.corr) * mkt + np.sqrt(1.0 - spec.corr) * idio
        lr = (drifts - 0.5 * vols**2) * dt + vols * np.sqrt(dt) * z

        if spec.shock_day is not None:
            if spec.reversal_shock:
                # V-shaped momentum reversal: recent laggards jump sharply vs. leaders
                cum_prior = lr[: spec.shock_day].sum(axis=0)
                order = np.argsort(cum_prior)
                bump = np.zeros(n_assets)
                bump[order[:5]] = abs(spec.shock_return)
                bump[order[-5:]] = -0.5 * abs(spec.shock_return)
                lr[spec.shock_day] += bump
            else:
                # Correlated liquidity / flash-crash gap-down across all assets
                lr[spec.shock_day] += spec.shock_return

        boundaries[spec.key] = (cursor, cursor + spec.n_days)
        cursor += spec.n_days
        all_log_returns.append(lr)

    stacked = np.vstack(all_log_returns)
    stacked[0, :] = 0.0
    prices_arr = 100.0 * np.exp(np.cumsum(stacked, axis=0))
    dates = pd.bdate_range(start="2023-01-02", periods=stacked.shape[0])
    cols = [f"ASSET_{i + 1:02d}" for i in range(n_assets)]
    return pd.DataFrame(prices_arr, index=dates, columns=cols), boundaries


def _svg_polyline(xs: list[float], ys: list[float], color: str, width: float = 2.4) -> str:
    pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys, strict=True))
    return f'<polyline fill="none" stroke="{color}" stroke-width="{width}" points="{pts}" />'


def write_equity_curve_svg(
    bench_eq: pd.Series,
    mom_eq: pd.Series,
    out_path: Path,
) -> None:
    """Render a clean, self-contained SVG equity curve with regime shading."""
    w, h = 860, 340
    pad_l, pad_r, pad_t, pad_b = 58, 24, 46, 46
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b

    n = len(bench_eq)
    all_vals = np.concatenate([bench_eq.to_numpy(), mom_eq.to_numpy()])
    ymin = float(min(all_vals.min(), 0.72)) * 0.96
    ymax = float(max(all_vals.max(), 1.15)) * 1.04

    def sx(i: int) -> float:
        return pad_l + (i / max(1, n - 1)) * plot_w

    def sy(v: float) -> float:
        return pad_t + (1.0 - (v - ymin) / max(1e-9, ymax - ymin)) * plot_h

    # Downsample slightly for compact SVG while keeping every major turn
    idxs = list(range(0, n, 2))
    if idxs[-1] != n - 1:
        idxs.append(n - 1)

    xs = [sx(i) for i in idxs]
    bench_ys = [sy(float(bench_eq.iloc[i])) for i in idxs]
    mom_ys = [sy(float(mom_eq.iloc[i])) for i in idxs]

    # Regime bands (252 trading days each)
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
  <text x="{pad_l}" y="26" fill="#e6edf3" font-size="15" font-weight="600">Quant Experiment: Cumulative Return Across 3 Market Regimes</text>
  <rect x="{w - 315}" y="14" width="12" height="4" rx="2" fill="#3fb950" />
  <text x="{w - 298}" y="20" fill="#e6edf3" font-size="11">Week 01 Momentum</text>
  <rect x="{w - 175}" y="14" width="12" height="4" rx="2" fill="#8b949e" />
  <text x="{w - 158}" y="20" fill="#8b949e" font-size="11">S&amp;P-Style Buy &amp; Hold</text>

  <!-- Grid -->
  {"".join(grid_lines)}
  <line x1="{pad_l}" y1="{y_100:.1f}" x2="{w - pad_r}" y2="{y_100:.1f}" stroke="#484f58" stroke-width="1.2" />

  <!-- Curves -->
  {_svg_polyline(xs, bench_ys, "#8b949e", 2.0)}
  {_svg_polyline(xs, mom_ys, "#3fb950", 2.6)}

  <!-- Regime Labels -->
  <text x="{(pad_l + y1_end) / 2:.1f}" y="{h - 16}" fill="#7ee787" font-size="11" text-anchor="middle">Year 1: Bull Rally</text>
  <text x="{(y1_end + y2_end) / 2:.1f}" y="{h - 16}" fill="#ffa198" font-size="11" text-anchor="middle">Year 2: Rate-Hike Bear + Flash Crash</text>
  <text x="{(y2_end + w - pad_r) / 2:.1f}" y="{h - 16}" fill="#79c0ff" font-size="11" text-anchor="middle">Year 3: Dispersion + V-Reversal</text>
</svg>
"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(svg, encoding="utf-8")


def write_regime_bars_svg(rows: list[dict], out_path: Path) -> None:
    """Render a simple side-by-side Max Drawdown comparison bar chart across regimes."""
    w, h = 860, 260
    pad_l, pad_r, pad_t, pad_b = 58, 24, 48, 52
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b

    max_dd_abs = max(
        max(abs(r["bench_max_dd"]), abs(r["mom_max_dd"])) for r in rows
    )
    scale_max = max(0.15, max_dd_abs * 1.18)

    group_w = plot_w / len(rows)
    bar_w = min(46.0, group_w * 0.26)
    bars_svg = []

    for i, row in enumerate(rows):
        cx = pad_l + (i + 0.5) * group_w
        b_h = (abs(row["bench_max_dd"]) / scale_max) * plot_h
        m_h = (abs(row["mom_max_dd"]) / scale_max) * plot_h

        bx = cx - bar_w - 4
        mx = cx + 4
        by = pad_t + plot_h - b_h
        my = pad_t + plot_h - m_h

        bars_svg.append(
            f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{b_h:.1f}" rx="4" fill="#8b949e" />'
            f'<text x="{bx + bar_w / 2:.1f}" y="{by - 6:.1f}" fill="#c9d1d9" font-size="11" text-anchor="middle">{row["bench_max_dd"] * 100:.1f}%</text>'
            f'<rect x="{mx:.1f}" y="{my:.1f}" width="{bar_w:.1f}" height="{m_h:.1f}" rx="4" fill="#3fb950" />'
            f'<text x="{mx + bar_w / 2:.1f}" y="{my - 6:.1f}" fill="#7ee787" font-size="11" text-anchor="middle">{row["mom_max_dd"] * 100:.1f}%</text>'
            f'<text x="{cx:.1f}" y="{h - 24}" fill="#e6edf3" font-size="11" text-anchor="middle">{row["short_label"]}</text>'
        )

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" font-family="-apple-system,BlinkMacSystemFont,Segoe UI,Helvetica,Arial,sans-serif">
  <rect width="{w}" height="{h}" rx="10" fill="#0d1117" />
  <text x="{pad_l}" y="28" fill="#e6edf3" font-size="15" font-weight="600">Max Drawdown by Market Regime (Lower Bar = Better Protection)</text>
  <rect x="{w - 315}" y="16" width="12" height="10" rx="2" fill="#3fb950" />
  <text x="{w - 298}" y="25" fill="#e6edf3" font-size="11">Week 01 Momentum</text>
  <rect x="{w - 175}" y="16" width="12" height="10" rx="2" fill="#8b949e" />
  <text x="{w - 158}" y="25" fill="#8b949e" font-size="11">S&amp;P-Style Buy &amp; Hold</text>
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
    mom = engine.run(prices, CrossSectionalMomentum(lookback_days=63, skip_days=10, top_k=5))

    regime_rows = []
    short_labels = {
        "y1_bull": "Year 1: Bull Rally",
        "y2_bear": "Year 2: Bear + Crash",
        "y3_recovery": "Year 3: Dispersion",
    }

    for spec in REGIMES:
        start, end = boundaries[spec.key]
        b_m = compute_risk_metrics(bench.net_returns.iloc[start:end])
        m_m = compute_risk_metrics(mom.net_returns.iloc[start:end])
        b_ret = float((1.0 + bench.net_returns.iloc[start:end]).prod() - 1.0)
        m_ret = float((1.0 + mom.net_returns.iloc[start:end]).prod() - 1.0)
        regime_rows.append(
            {
                "key": spec.key,
                "label": spec.label,
                "short_label": short_labels[spec.key],
                "period_tag": spec.period_tag,
                "bench_return": round(b_ret, 4),
                "mom_return": round(m_ret, 4),
                "bench_sharpe": round(b_m.sharpe, 3),
                "mom_sharpe": round(m_m.sharpe, 3),
                "bench_max_dd": round(b_m.max_drawdown, 4),
                "mom_max_dd": round(m_m.max_drawdown, 4),
            }
        )

    # Also compute full 3-year multi-regime totals + baseline single-regime benchmark
    base_market = generate_correlated_market(MarketConfig(n_assets=20, n_days=756, seed=42))
    base_bench = engine.run(base_market.prices, BuyAndHoldBenchmark())
    base_mom = engine.run(
        base_market.prices, CrossSectionalMomentum(lookback_days=126, skip_days=21, top_k=5)
    )

    payload = {
        "multi_regime_overall": {
            "benchmark": bench.summary(),
            "week01_momentum": mom.summary(),
        },
        "by_regime": regime_rows,
        "standard_benchmark": {
            "benchmark": base_bench.summary(),
            "week01_momentum": base_mom.summary(),
        },
    }

    Path("reports").mkdir(exist_ok=True)
    Path("reports/regime_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    write_equity_curve_svg(bench.equity_curve, mom.equity_curve, Path("assets/equity_curve.svg"))
    write_regime_bars_svg(regime_rows, Path("assets/regime_comparison.svg"))
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
