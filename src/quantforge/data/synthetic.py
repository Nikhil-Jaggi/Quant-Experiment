"""Deterministic multi-asset synthetic market data generator for reproducible research."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class MarketConfig:
    """Configuration for correlated multi-asset Geometric Brownian Motion simulation."""

    n_assets: int = 20
    n_days: int = 756
    start_date: str = "2023-01-02"
    annual_drift_mean: float = 0.08
    annual_drift_std: float = 0.06
    annual_vol_mean: float = 0.22
    annual_vol_std: float = 0.05
    market_correlation: float = 0.35
    seed: int = 42


@dataclass(frozen=True)
class SyntheticMarket:
    """Container for simulated daily close prices and simple returns."""

    prices: pd.DataFrame
    returns: pd.DataFrame
    config: MarketConfig


def generate_correlated_market(config: MarketConfig | None = None) -> SyntheticMarket:
    """Generate a reproducible correlated multi-asset daily price panel.

    Uses a single-factor correlation structure (common market factor + idiosyncratic
    shocks) with asset-level drifts and volatilities so cross-sectional and
    time-series strategies can be tested deterministically offline.
    """
    cfg = config or MarketConfig()
    if cfg.n_assets < 2:
        raise ValueError("n_assets must be at least 2")
    if cfg.n_days < 2:
        raise ValueError("n_days must be at least 2")
    if not (0.0 <= cfg.market_correlation < 1.0):
        raise ValueError("market_correlation must be in [0.0, 1.0)")

    rng = np.random.default_rng(cfg.seed)
    dt = 1.0 / 252.0

    drifts = rng.normal(cfg.annual_drift_mean, cfg.annual_drift_std, size=cfg.n_assets)
    vols = np.clip(
        rng.normal(cfg.annual_vol_mean, cfg.annual_vol_std, size=cfg.n_assets),
        0.05,
        0.80,
    )

    rho = cfg.market_correlation
    market_shock = rng.standard_normal(size=(cfg.n_days, 1))
    idio_shock = rng.standard_normal(size=(cfg.n_days, cfg.n_assets))
    correlated_z = np.sqrt(rho) * market_shock + np.sqrt(1.0 - rho) * idio_shock

    log_returns = (drifts - 0.5 * vols**2) * dt + vols * np.sqrt(dt) * correlated_z
    log_returns[0, :] = 0.0

    price_paths = 100.0 * np.exp(np.cumsum(log_returns, axis=0))
    dates = pd.bdate_range(start=cfg.start_date, periods=cfg.n_days)
    tickers = [f"ASSET_{i + 1:02d}" for i in range(cfg.n_assets)]

    prices = pd.DataFrame(price_paths, index=dates, columns=tickers)
    returns = prices.pct_change().fillna(0.0)
    return SyntheticMarket(prices=prices, returns=returns, config=cfg)
