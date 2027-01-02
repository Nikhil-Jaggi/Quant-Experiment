import numpy as np
import pandas as pd
import pytest

from quantforge.backtest.engine import BacktestConfig, BacktestEngine
from quantforge.data.regimes import build_multi_regime_prices
from quantforge.data.synthetic import MarketConfig, generate_correlated_market
from quantforge.optimization.hrp import (
    compute_hrp_weights,
    cov_to_corr,
    estimate_covariance,
    hrp_allocate,
    ledoit_wolf_shrinkage,
)
from quantforge.strategies.composite import CompositeStrategy
from quantforge.strategies.week01_momentum import CrossSectionalMomentum
from quantforge.strategies.week02_pairs import CointegratedPairsTrading
from quantforge.strategies.week03_tsmom import TimeSeriesMomentum
from quantforge.strategies.week04_hrp import HierarchicalRiskParityStrategy


def test_ledoit_wolf_shrinkage_handles_ill_conditioned_windows() -> None:
    rng = np.random.default_rng(17)
    # T < N wide matrix where sample covariance is rank-deficient
    returns = rng.normal(0.0, 0.015, size=(12, 20))
    shrunk, intensity = ledoit_wolf_shrinkage(returns)

    assert shrunk.shape == (20, 20)
    assert np.allclose(shrunk, shrunk.T, atol=1e-12)
    assert 0.0 <= intensity <= 1.0
    eigvals = np.linalg.eigvalsh(shrunk)
    assert np.all(eigvals > 0.0)


def test_compute_hrp_weights_matches_inverse_variance_on_uncorrelated_assets() -> None:
    # Two uncorrelated assets: HRP recursive bisection must match exact inverse-variance
    cov = np.diag([0.01, 0.04])
    res = compute_hrp_weights(cov, linkage_method="single")

    assert np.isclose(res.weights.sum(), 1.0)
    assert np.all(res.weights >= 0.0)
    assert np.allclose(res.weights, np.array([0.8, 0.2]), atol=1e-10)


def test_compute_hrp_weights_diversifies_correlated_cluster_and_enforces_cap() -> None:
    # Assets 0 & 1 are highly correlated (same risk cluster); Asset 2 is orthogonal
    corr = np.array(
        [
            [1.0, 0.92, 0.05],
            [0.92, 1.0, 0.05],
            [0.05, 0.05, 1.0],
        ]
    )
    vols = np.array([0.15, 0.15, 0.15])
    cov = np.outer(vols, vols) * corr

    res = compute_hrp_weights(cov, linkage_method="ward")
    assert np.isclose(res.weights.sum(), 1.0)
    # Independent cluster (Asset 2) receives larger allocation than either duplicate in {0, 1}
    assert res.weights[2] > res.weights[0]
    assert np.isclose(res.weights[0], res.weights[1], atol=1e-8)

    capped = compute_hrp_weights(cov, linkage_method="ward", max_weight=0.40)
    assert np.isclose(capped.weights.sum(), 1.0)
    assert np.all(capped.weights <= 0.40 + 1e-12)


def test_hrp_allocate_supports_cov_methods_and_validates_inputs() -> None:
    rng = np.random.default_rng(42)
    rets = rng.normal(0.0, 0.01, size=(60, 5))
    for method in ("sample", "ewma", "ledoit_wolf", "shrunk_ewma"):
        for link in ("single", "complete", "average", "ward"):
            for risk_m in ("variance", "semivariance"):
                res = hrp_allocate(
                    rets,
                    cov_method=method,  # type: ignore[arg-type]
                    linkage_method=link,  # type: ignore[arg-type]
                    risk_measure=risk_m,  # type: ignore[arg-type]
                )
                assert np.isclose(res.weights.sum(), 1.0)
                assert np.all(res.weights >= 0.0)

    # Shrunk EWMA remains strictly PD on rank-deficient wide windows (T < N)
    wide = rng.normal(0.0, 0.015, size=(12, 20))
    shrunk_ewma_cov, intensity = estimate_covariance(wide, method="shrunk_ewma", ewma_span=8)
    assert intensity is not None and 0.0 <= intensity <= 1.0
    assert np.all(np.linalg.eigvalsh(shrunk_ewma_cov) > 0.0)

    # Semivariance penalizes left-tail skew more heavily than symmetric variance
    pos_skew = np.array([0.04, -0.005] * 30)
    neg_skew = np.array([0.005, -0.04] * 30)
    skew_rets = np.column_stack([pos_skew, neg_skew])
    res_var = hrp_allocate(skew_rets, cov_method="sample", risk_measure="variance")
    res_semi = hrp_allocate(skew_rets, cov_method="sample", risk_measure="semivariance")
    assert res_semi.weights[0] > res_var.weights[0]

    cov_zero = np.zeros((3, 3))
    corr_safe = cov_to_corr(cov_zero)
    assert np.allclose(corr_safe, np.eye(3))

    # Exact 1/N cap boundary remains feasible
    eq_capped = compute_hrp_weights(np.diag([0.01, 0.02, 0.04, 0.08]), max_weight=0.25)
    assert np.allclose(eq_capped.weights, np.full(4, 0.25), atol=1e-10)

    with pytest.raises(ValueError, match="cov_method"):
        estimate_covariance(rets, method="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="risk_measure"):
        hrp_allocate(rets, risk_measure="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="linkage_method"):
        compute_hrp_weights(np.eye(3), linkage_method="median")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Infeasible max_weight"):
        compute_hrp_weights(np.eye(4), max_weight=0.10)


def test_week04_strategy_validates_parameters() -> None:
    with pytest.raises(ValueError, match="cov_lookback"):
        HierarchicalRiskParityStrategy(cov_lookback=5)
    with pytest.raises(ValueError, match="cov_method"):
        HierarchicalRiskParityStrategy(cov_method="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="linkage_method"):
        HierarchicalRiskParityStrategy(linkage_method="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="rebalance_every"):
        HierarchicalRiskParityStrategy(rebalance_every=0)
    with pytest.raises(ValueError, match="regime_long_vol_lookback"):
        HierarchicalRiskParityStrategy(
            regime_short_vol_lookback=30,
            regime_long_vol_lookback=30,
        )
    with pytest.raises(ValueError, match="regime_min_exposure"):
        HierarchicalRiskParityStrategy(regime_min_exposure=1.2)
    with pytest.raises(ValueError, match="regime_guard_drop"):
        HierarchicalRiskParityStrategy(regime_guard_drop=0.0)
    with pytest.raises(ValueError, match="risk_measure"):
        HierarchicalRiskParityStrategy(risk_measure="cvar")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_drawdown_limit"):
        HierarchicalRiskParityStrategy(max_drawdown_limit=0.05)


def test_week04_refined_hrp_is_strictly_causal_and_long_only() -> None:
    prices, _ = build_multi_regime_prices(n_assets=12, seed=42)
    strategy = HierarchicalRiskParityStrategy(
        cov_lookback=126,
        cov_method="ledoit_wolf",
        linkage_method="ward",
        rebalance_every=5,
        max_asset_weight=0.15,
        min_weight_change=0.005,
        regime_filter=True,
        regime_short_vol_lookback=21,
        regime_long_vol_lookback=126,
        regime_vol_ratio_threshold=1.15,
        regime_vol_ratio_span=0.50,
        regime_corr_lookback=42,
        regime_high_corr=0.45,
        regime_min_exposure=0.20,
        regime_guard_drop=0.10,
        target_vol=0.08,
        vol_scale_lookback=21,
        max_leverage=1.0,
        max_drawdown_limit=-0.06,
        drawdown_scale=0.50,
    )
    t_cut = 340
    full_w = strategy.generate_weights(prices)
    trunc_w = strategy.generate_weights(prices.iloc[:t_cut])

    assert np.allclose(full_w.iloc[:126].to_numpy(), 0.0)
    assert np.allclose(full_w.iloc[:t_cut].to_numpy(), trunc_w.to_numpy(), atol=1e-12)
    assert (full_w >= -1e-12).all().all()
    assert (full_w.sum(axis=1) <= 1.0 + 1e-12).all()


def test_macro_vol_regime_filter_derisks_in_high_vol_stress() -> None:
    # Build calm regime followed by high-volatility, high-correlation crisis regime
    rng = np.random.default_rng(7)
    n_calm, n_crisis = 160, 80
    n_assets = 8
    calm_mkt = rng.normal(0.0005, 0.004, size=(n_calm, 1))
    calm_idio = rng.normal(0.0, 0.006, size=(n_calm, n_assets))
    calm_rets = 0.3 * calm_mkt + 0.95 * calm_idio

    crisis_mkt = rng.normal(-0.002, 0.025, size=(n_crisis, 1))
    crisis_idio = rng.normal(0.0, 0.010, size=(n_crisis, n_assets))
    crisis_rets = 0.85 * crisis_mkt + 0.52 * crisis_idio

    rets = np.vstack([calm_rets, crisis_rets])
    dates = pd.bdate_range("2024-01-01", periods=len(rets))
    prices = pd.DataFrame(
        100.0 * np.cumprod(1.0 + rets, axis=0),
        index=dates,
        columns=[f"A{i}" for i in range(n_assets)],
    )

    unfiltered = HierarchicalRiskParityStrategy(
        cov_lookback=63,
        cov_method="ledoit_wolf",
        linkage_method="ward",
        rebalance_every=5,
        regime_filter=False,
    )
    filtered = HierarchicalRiskParityStrategy(
        cov_lookback=63,
        cov_method="ledoit_wolf",
        linkage_method="ward",
        rebalance_every=5,
        regime_filter=True,
        regime_short_vol_lookback=15,
        regime_long_vol_lookback=90,
        regime_vol_ratio_threshold=1.15,
        regime_vol_ratio_span=0.50,
        regime_corr_lookback=30,
        regime_high_corr=0.45,
        regime_min_exposure=0.20,
    )

    gross_un = unfiltered.generate_weights(prices).sum(axis=1)
    gross_fi = filtered.generate_weights(prices).sum(axis=1)

    # Calm period stays near full investment; crisis period de-risks materially
    assert gross_fi.iloc[110:155].mean() > 0.80
    assert gross_fi.iloc[185:].mean() < 0.50 * gross_un.iloc[185:].mean()


def test_four_sleeve_all_weather_composite_runs_cleanly() -> None:
    market = generate_correlated_market(MarketConfig(n_assets=14, n_days=340, seed=42))
    w01 = CrossSectionalMomentum(
        lookback_days=63,
        skip_days=10,
        top_k=3,
        rebalance_every=10,
        rank_buffer=1,
        vol_lookback=20,
        target_vol=0.06,
    )
    w02 = CointegratedPairsTrading(
        formation_window=126,
        formation_interval=21,
        zscore_window=42,
        p_value_threshold=0.05,
        adf_lags=0,
        entry_z=1.75,
        exit_z=0.25,
        stop_z=3.75,
        max_pairs=4,
        independent_pair_sizing=True,
        target_vol=0.06,
    )
    w03 = TimeSeriesMomentum(
        lookback_days=(21, 63, 126),
        vol_lookback=30,
        vol_ewma=True,
        continuous_signal=True,
        entry_threshold=0.25,
        rebalance_every=5,
        target_vol=0.08,
    )
    w04 = HierarchicalRiskParityStrategy(
        cov_lookback=126,
        cov_method="ledoit_wolf",
        linkage_method="ward",
        rebalance_every=5,
        regime_filter=True,
        target_vol=0.08,
    )
    all_weather = CompositeStrategy(
        strategies=[w01, w02, w03, w04],
        sleeve_weights=[0.20, 0.35, 0.25, 0.20],
        name="all_weather_4_sleeve",
    )
    res = BacktestEngine(BacktestConfig(cost_bps=5.0, slippage_bps=2.0)).run(
        market.prices, all_weather
    )
    assert res.summary()["strategy"] == "all_weather_4_sleeve"
    assert np.isfinite(res.metrics.sharpe)


def test_daily_regime_guard_derisks_between_weekly_rebalances() -> None:
    rng = np.random.default_rng(19)
    n_calm, n_shock = 141, 11
    n_assets = 6
    calm_rets = rng.normal(0.0005, 0.004, size=(n_calm, n_assets))
    shock_rets = np.full((n_shock, n_assets), -0.045)
    rets = np.vstack([calm_rets, shock_rets])
    dates = pd.bdate_range("2024-01-01", periods=len(rets))
    prices = pd.DataFrame(
        100.0 * np.cumprod(1.0 + rets, axis=0),
        index=dates,
        columns=[f"A{i}" for i in range(n_assets)],
    )

    common_kw = dict(
        cov_lookback=63,
        cov_method="ledoit_wolf",
        linkage_method="ward",
        rebalance_every=10,
        regime_filter=True,
        regime_short_vol_lookback=15,
        regime_long_vol_lookback=90,
        regime_vol_ratio_threshold=1.15,
        regime_vol_ratio_span=0.50,
        regime_corr_lookback=30,
        regime_high_corr=0.45,
        regime_high_vol=0.18,
        regime_min_exposure=0.20,
    )
    no_guard = HierarchicalRiskParityStrategy(**common_kw, regime_guard_drop=None)
    guarded = HierarchicalRiskParityStrategy(**common_kw, regime_guard_drop=0.10)

    # First rebalance is at idx=90; scheduled rebalances are idx=100, ..., 140, 150.
    # Shock begins at off-schedule idx=141; check idx=142 before idx=150 rebalance.
    w_no_guard = no_guard.generate_weights(prices)
    w_guarded = guarded.generate_weights(prices)

    assert w_guarded.iloc[142].sum() < 0.60 * w_no_guard.iloc[142].sum()
    trunc_guarded = guarded.generate_weights(prices.iloc[:143])
    assert np.allclose(w_guarded.iloc[:143].to_numpy(), trunc_guarded.to_numpy(), atol=1e-12)
