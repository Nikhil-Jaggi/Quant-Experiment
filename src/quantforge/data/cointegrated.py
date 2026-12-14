"""Deterministic cointegrated multi-asset market generator for statistical arbitrage research."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from quantforge.data.synthetic import MarketConfig, SyntheticMarket


@dataclass(frozen=True)
class CointegratedMarketConfig:
    """Configuration for a correlated multi-asset panel containing true cointegrated pairs.

    Generates `n_coint_pairs` genuine I(1) cointegrated asset pairs (sharing common
    stochastic trends with stationary Ornstein-Uhlenbeck log spreads) alongside
    `n_assets - 2 * n_coint_pairs` un-cointegrated decoy GBM assets.
    """

    n_assets: int = 20
    n_days: int = 756
    n_coint_pairs: int = 6
    start_date: str = "2023-01-02"
    annual_drift_mean: float = 0.06
    annual_drift_std: float = 0.05
    annual_vol_mean: float = 0.20
    market_correlation: float = 0.35
    half_life_range: tuple[float, float] = (4.0, 10.0)
    spread_daily_vol: float = 0.012
    beta_range: tuple[float, float] = (0.75, 1.35)
    break_pair_day: int | None = None
    break_drift_per_day: float = 0.004
    seed: int = 42


def generate_cointegrated_market(
    config: CointegratedMarketConfig | None = None,
) -> SyntheticMarket:
    """Generate a reproducible equity-like market containing cointegrated pairs and decoys."""
    cfg = config or CointegratedMarketConfig()
    if cfg.n_assets < 2:
        raise ValueError("n_assets must be at least 2")
    if cfg.n_days < 30:
        raise ValueError("n_days must be at least 30")
    if cfg.n_coint_pairs < 1 or 2 * cfg.n_coint_pairs > cfg.n_assets:
        raise ValueError("n_coint_pairs must satisfy 1 <= 2 * n_coint_pairs <= n_assets")
    if not (0.0 <= cfg.market_correlation < 1.0):
        raise ValueError("market_correlation must be in [0.0, 1.0)")
    if cfg.half_life_range[0] <= 0.0 or cfg.half_life_range[1] < cfg.half_life_range[0]:
        raise ValueError("half_life_range must be positive and ordered (min, max)")
    if cfg.spread_daily_vol <= 0.0:
        raise ValueError("spread_daily_vol must be strictly positive")
    if cfg.beta_range[0] <= 0.0 or cfg.beta_range[1] < cfg.beta_range[0]:
        raise ValueError("beta_range must be positive and ordered (min, max)")

    rng = np.random.default_rng(cfg.seed)
    dt = 1.0 / 252.0
    rho = cfg.market_correlation

    market_shock = rng.standard_normal(size=(cfg.n_days, 1))
    log_prices = np.zeros((cfg.n_days, cfg.n_assets), dtype=float)
    base_log_price = np.log(100.0)

    # 1. Construct genuine cointegrated pairs sharing common stochastic trends
    for k in range(cfg.n_coint_pairs):
        col_y = 2 * k
        col_x = 2 * k + 1

        trend_drift = rng.normal(cfg.annual_drift_mean, cfg.annual_drift_std)
        trend_vol = float(np.clip(rng.normal(cfg.annual_vol_mean, 0.04), 0.08, 0.50))
        beta = float(rng.uniform(cfg.beta_range[0], cfg.beta_range[1]))
        half_life = float(rng.uniform(cfg.half_life_range[0], cfg.half_life_range[1]))
        phi = float(np.exp(-np.log(2.0) / half_life))

        idio_shock = rng.standard_normal(size=cfg.n_days)
        z_trend = np.sqrt(rho) * market_shock[:, 0] + np.sqrt(1.0 - rho) * idio_shock
        trend_lr = (trend_drift - 0.5 * trend_vol**2) * dt + trend_vol * np.sqrt(dt) * z_trend
        trend_lr[0] = 0.0
        common_trend = np.cumsum(trend_lr)

        spread = np.zeros(cfg.n_days, dtype=float)
        spread_shocks = rng.normal(0.0, cfg.spread_daily_vol, size=cfg.n_days)
        for t in range(1, cfg.n_days):
            drift_break = (
                cfg.break_drift_per_day
                if (k == 0 and cfg.break_pair_day is not None and t >= cfg.break_pair_day)
                else 0.0
            )
            spread[t] = phi * spread[t - 1] + spread_shocks[t] + drift_break

        # Ensure log_prices[t, col_y] - beta * log_prices[t, col_x] = const + spread[t]
        # without regressor endogeneity so OLS consistently recovers beta.
        log_prices[:, col_x] = base_log_price + common_trend
        log_prices[:, col_y] = base_log_price + beta * common_trend + spread

    # 2. Construct un-cointegrated decoy assets (independent idiosyncratic random walks)
    n_coint_assets = 2 * cfg.n_coint_pairs
    for j in range(n_coint_assets, cfg.n_assets):
        drift = rng.normal(cfg.annual_drift_mean, cfg.annual_drift_std)
        vol = float(np.clip(rng.normal(cfg.annual_vol_mean, 0.05), 0.08, 0.60))
        idio = rng.standard_normal(size=cfg.n_days)
        z = np.sqrt(rho) * market_shock[:, 0] + np.sqrt(1.0 - rho) * idio
        lr = (drift - 0.5 * vol**2) * dt + vol * np.sqrt(dt) * z
        lr[0] = 0.0
        log_prices[:, j] = base_log_price + np.cumsum(lr)

    price_paths = np.exp(log_prices)
    dates = pd.bdate_range(start=cfg.start_date, periods=cfg.n_days)
    tickers = [f"ASSET_{i + 1:02d}" for i in range(cfg.n_assets)]
    prices = pd.DataFrame(price_paths, index=dates, columns=tickers)
    returns = prices.pct_change().fillna(0.0)

    # Reuse MarketConfig metadata wrapper for SyntheticMarket compatibility
    compat_cfg = MarketConfig(
        n_assets=cfg.n_assets,
        n_days=cfg.n_days,
        start_date=cfg.start_date,
        annual_drift_mean=cfg.annual_drift_mean,
        annual_drift_std=cfg.annual_drift_std,
        annual_vol_mean=cfg.annual_vol_mean,
        market_correlation=cfg.market_correlation,
        seed=cfg.seed,
    )
    return SyntheticMarket(prices=prices, returns=returns, config=compat_cfg)
