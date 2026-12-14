"""Multi-regime synthetic market generator with macro shifts and stress shocks."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class RegimeSpec:
    """Parameters defining one synthetic market regime and optional stress shock."""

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


DEFAULT_REGIMES: list[RegimeSpec] = [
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
        description=(
            "Negative equity drift, elevated volatility, and tighter cross-asset correlation."
        ),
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


def build_multi_regime_prices(
    n_assets: int = 20,
    seed: int = 42,
    regimes: list[RegimeSpec] | None = None,
) -> tuple[pd.DataFrame, dict[str, tuple[int, int]]]:
    """Stitch distinct yearly regimes (including stress events) into one continuous panel."""
    if n_assets < 2:
        raise ValueError("n_assets must be at least 2")

    specs = regimes or DEFAULT_REGIMES
    rng = np.random.default_rng(seed)
    dt = 1.0 / 252.0
    all_log_returns: list[np.ndarray] = []
    boundaries: dict[str, tuple[int, int]] = {}
    cursor = 0

    for spec in specs:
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
                k_shock = min(5, n_assets // 2)
                bump[order[:k_shock]] = abs(spec.shock_return)
                bump[order[-k_shock:]] = -0.5 * abs(spec.shock_return)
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
