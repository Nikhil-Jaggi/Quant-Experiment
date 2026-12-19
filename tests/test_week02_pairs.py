import numpy as np
import pandas as pd
import pytest

from quantforge.backtest.engine import BacktestConfig, BacktestEngine
from quantforge.data.cointegrated import CointegratedMarketConfig, generate_cointegrated_market
from quantforge.strategies.week02_pairs import (
    CointegratedPairsTrading,
    _TrackedPair,
    engle_granger_test,
    select_cointegrated_pairs,
)


def test_engle_granger_detects_cointegrated_pair_and_rejects_random_walks() -> None:
    rng = np.random.default_rng(123)
    n = 252
    x = np.cumsum(rng.normal(0.0, 0.015, size=n))
    spread = np.zeros(n)
    phi = np.exp(-np.log(2.0) / 10.0)
    for t in range(1, n):
        spread[t] = phi * spread[t - 1] + rng.normal(0.0, 0.01)
    y_coint = 0.4 + 1.2 * x + spread

    coint_res = engle_granger_test(y_coint, x, max_lags=1, asset_y="Y", asset_x="X")
    assert coint_res.p_value < 0.05
    assert 0.9 < coint_res.beta < 1.5
    assert 3.0 < coint_res.half_life < 30.0

    y_indep = np.cumsum(rng.normal(0.0, 0.015, size=n))
    rw_res = engle_granger_test(y_indep, x, max_lags=1, asset_y="Y_RW", asset_x="X")
    assert rw_res.p_value > 0.05


def test_generate_cointegrated_market_is_deterministic_and_discoverable() -> None:
    cfg = CointegratedMarketConfig(n_assets=12, n_days=300, n_coint_pairs=4, seed=42)
    m1 = generate_cointegrated_market(cfg)
    m2 = generate_cointegrated_market(cfg)

    pd.testing.assert_frame_equal(m1.prices, m2.prices)
    assert m1.prices.shape == (300, 12)
    assert (m1.prices > 0.0).all().all()

    selected = select_cointegrated_pairs(
        np.log(m1.prices.iloc[:252]),
        p_value_threshold=0.05,
        adf_lags=0,
        max_half_life=25.0,
        max_pairs=4,
        allow_overlapping_assets=False,
    )
    assert len(selected) >= 3
    true_pairs = {
        ("ASSET_01", "ASSET_02"),
        ("ASSET_03", "ASSET_04"),
        ("ASSET_05", "ASSET_06"),
        ("ASSET_07", "ASSET_08"),
    }
    found = {tuple(sorted((r.asset_y, r.asset_x))) for r in selected}
    assert len(found & true_pairs) >= 3


def test_pairs_strategy_validates_parameters() -> None:
    with pytest.raises(ValueError, match="formation_window"):
        CointegratedPairsTrading(formation_window=20)
    with pytest.raises(ValueError, match="zscore_window"):
        CointegratedPairsTrading(formation_window=60, zscore_window=80)
    with pytest.raises(ValueError, match="exit_z"):
        CointegratedPairsTrading(entry_z=2.0, exit_z=2.0)
    with pytest.raises(ValueError, match="stop_z"):
        CointegratedPairsTrading(entry_z=2.0, stop_z=1.5)
    with pytest.raises(ValueError, match="max_half_life"):
        CointegratedPairsTrading(min_half_life=10.0, max_half_life=5.0)
    with pytest.raises(ValueError, match="max_drawdown_limit"):
        CointegratedPairsTrading(max_drawdown_limit=0.1)
    with pytest.raises(ValueError, match="max_pair_leverage"):
        CointegratedPairsTrading(max_pair_leverage=0.0)


def test_cointegrated_pairs_strategy_is_strictly_causal() -> None:
    market = generate_cointegrated_market(
        CointegratedMarketConfig(n_assets=12, n_days=320, n_coint_pairs=4, seed=7)
    )
    strategy = CointegratedPairsTrading(
        formation_window=100,
        formation_interval=20,
        zscore_window=20,
        entry_z=1.75,
        exit_z=0.4,
        stop_z=3.5,
        max_pairs=4,
        max_half_life=40.0,
        allow_overlapping_assets=False,
        max_holding_days=35,
        inverse_vol_sizing=True,
        target_vol=0.06,
        max_drawdown_limit=-0.05,
    )
    t_cut = 240
    full_w = strategy.generate_weights(market.prices)
    trunc_w = strategy.generate_weights(market.prices.iloc[:t_cut])

    assert np.allclose(full_w.iloc[:99].to_numpy(), 0.0)
    assert np.allclose(full_w.iloc[:t_cut].to_numpy(), trunc_w.to_numpy(), atol=1e-12)


def test_pairs_weights_respect_hedge_neutrality_and_leverage_cap() -> None:
    market = generate_cointegrated_market(
        CointegratedMarketConfig(n_assets=12, n_days=350, n_coint_pairs=4, seed=42)
    )
    eq_dollar = CointegratedPairsTrading(
        formation_window=100,
        formation_interval=20,
        zscore_window=20,
        entry_z=1.5,
        exit_z=0.3,
        max_pairs=4,
        hedge_weighted=False,
    )
    w_eq = eq_dollar.generate_weights(market.prices)
    assert np.allclose(w_eq.sum(axis=1).to_numpy(), 0.0, atol=1e-12)
    assert (w_eq.abs().sum(axis=1) <= 1.0 + 1e-12).all()

    refined = CointegratedPairsTrading(
        formation_window=100,
        formation_interval=20,
        zscore_window=20,
        entry_z=1.5,
        exit_z=0.3,
        stop_z=3.5,
        max_pairs=4,
        hedge_weighted=True,
        inverse_vol_sizing=True,
        target_vol=0.06,
        max_leverage=1.4,
    )
    w_ref = refined.generate_weights(market.prices)
    assert (w_ref.abs().sum(axis=1) <= 1.4 + 1e-12).all()
    assert (w_ref.abs().sum(axis=1) > 0.0).any()


def test_stop_loss_cuts_exposure_on_structural_spread_break() -> None:
    # Construct a deterministic 2-asset pair that is cointegrated for 195 days, then diverges
    rng = np.random.default_rng(42)
    n_days = 260
    dates = pd.bdate_range("2024-01-01", periods=n_days)
    common = np.cumsum(rng.normal(0.0002, 0.015, size=n_days))
    spread = np.zeros(n_days)
    phi = np.exp(-np.log(2.0) / 5.0)
    for t in range(1, 195):
        spread[t] = phi * spread[t - 1] + rng.normal(0.0, 0.010)
    # Structural break: initial gap + ongoing divergence triggers stop_z while staying > exit_z
    spread[195] = spread[194] + 0.08
    for t in range(196, n_days):
        spread[t] = spread[t - 1] + 0.012

    p_y = 100.0 * np.exp(common + spread)
    p_x = 100.0 * np.exp(common)
    prices = pd.DataFrame({"ASSET_Y": p_y, "ASSET_X": p_x}, index=dates)

    no_stop = CointegratedPairsTrading(
        formation_window=180,
        formation_interval=180,
        zscore_window=20,
        p_value_threshold=0.05,
        adf_lags=0,
        entry_z=1.25,
        exit_z=0.4,
        stop_z=None,
        max_pairs=1,
    )
    with_stop = CointegratedPairsTrading(
        formation_window=180,
        formation_interval=180,
        zscore_window=20,
        p_value_threshold=0.05,
        adf_lags=0,
        entry_z=1.25,
        exit_z=0.4,
        stop_z=2.5,
        max_pairs=1,
    )
    res_no_stop = BacktestEngine().run(prices, no_stop)
    res_with_stop = BacktestEngine().run(prices, with_stop)

    assert res_with_stop.equity_curve.iloc[-1] > res_no_stop.equity_curve.iloc[-1]
    assert (with_stop.generate_weights(prices).iloc[-10:].abs().sum(axis=1) == 0.0).all()


def test_backtest_engine_runs_week02_pairs_trading_with_costs() -> None:
    market = generate_cointegrated_market(
        CointegratedMarketConfig(n_assets=16, n_days=504, n_coint_pairs=5, seed=42)
    )
    strategy = CointegratedPairsTrading(
        formation_window=252,
        formation_interval=21,
        zscore_window=21,
        p_value_threshold=0.02,
        adf_lags=0,
        entry_z=1.75,
        exit_z=0.25,
        stop_z=3.75,
        max_pairs=5,
        max_half_life=20.0,
        allow_overlapping_assets=False,
        max_holding_days=35,
    )
    zero_cost = BacktestEngine(BacktestConfig(cost_bps=0.0, slippage_bps=0.0)).run(
        market.prices, strategy
    )
    with_cost = BacktestEngine(BacktestConfig(cost_bps=5.0, slippage_bps=2.0)).run(
        market.prices, strategy
    )

    assert with_cost.annual_turnover > 0.0
    assert with_cost.equity_curve.iloc[-1] < zero_cost.equity_curve.iloc[-1]
    assert with_cost.metrics.sharpe > 0.0
    assert with_cost.summary()["strategy"] == "week02_cointegrated_pairs"


def test_independent_pair_sizing_is_causal_and_eliminates_resize_churn() -> None:
    market = generate_cointegrated_market(
        CointegratedMarketConfig(n_assets=16, n_days=400, n_coint_pairs=5, seed=42)
    )
    strat = CointegratedPairsTrading(
        formation_window=126,
        formation_interval=21,
        zscore_window=42,
        p_value_threshold=0.02,
        adf_lags=0,
        entry_z=1.75,
        exit_z=0.25,
        stop_z=3.75,
        max_pairs=5,
        max_half_life=20.0,
        allow_overlapping_assets=False,
        max_holding_days=35,
        independent_pair_sizing=True,
        max_pair_leverage=0.45,
        target_vol=0.06,
        max_leverage=2.5,
        max_drawdown_limit=None,
    )
    t_cut = 300
    full_w = strat.generate_weights(market.prices)
    trunc_w = strat.generate_weights(market.prices.iloc[:t_cut])
    assert np.allclose(full_w.iloc[:t_cut].to_numpy(), trunc_w.to_numpy(), atol=1e-12)

    # Whenever an asset remains in an open trade across consecutive bars, its weight
    # must stay frozen (no cross-pair resize churn when other pairs open or close).
    prev_w = full_w.shift(1).fillna(0.0)
    both_open = (full_w.abs() > 1e-12) & (prev_w.abs() > 1e-12)
    same_sign = (full_w * prev_w) > 0.0
    stay_open = both_open & same_sign
    assert stay_open.any().any()
    diffs = (full_w - prev_w).abs().where(stay_open, 0.0)
    assert np.allclose(diffs.to_numpy(), 0.0, atol=1e-12)


def test_stop_cooldown_persists_across_formation_refresh() -> None:
    rng = np.random.default_rng(11)
    n_days = 220
    dates = pd.bdate_range("2024-01-01", periods=n_days)
    common = np.cumsum(rng.normal(0.0, 0.015, size=n_days))
    spread = np.zeros(n_days)
    phi = np.exp(-np.log(2.0) / 5.0)
    for t in range(1, 180):
        spread[t] = phi * spread[t - 1] + rng.normal(0.0, 0.008)
    # Enter short at t=180 (z > entry_z), trigger stop_z at t=181, then hover around z ~ 1.7
    # across formation_interval=5 ticks without reverting below exit_z.
    spread[180] = 0.022
    spread[181] = 0.065
    for t in range(182, n_days):
        spread[t] = 0.022

    p_y = 100.0 * np.exp(common + spread)
    p_x = 100.0 * np.exp(common)
    prices = pd.DataFrame({"ASSET_Y": p_y, "ASSET_X": p_x}, index=dates)

    strat = CointegratedPairsTrading(
        formation_window=180,
        formation_interval=5,
        zscore_window=20,
        p_value_threshold=0.05,
        adf_lags=0,
        entry_z=1.25,
        exit_z=0.4,
        stop_z=2.5,
        max_pairs=1,
        independent_pair_sizing=True,
    )
    weights = strat.generate_weights(prices)
    # Pair enters on t=180, stops out on t=181, and stays flat across the t=184 and t=189
    # formation refreshes while z remains elevated above exit_z (until rolling window resets).
    assert weights.iloc[180].abs().sum() > 0.0
    assert (weights.iloc[181:195].abs().sum(axis=1) == 0.0).all()


def test_batched_adf_matches_single_pair_engle_granger_for_multiple_lags() -> None:
    market = generate_cointegrated_market(
        CointegratedMarketConfig(n_assets=10, n_days=180, n_coint_pairs=3, seed=19)
    )
    log_px = np.log(market.prices)
    for lags in (1, 2):
        selected = select_cointegrated_pairs(
            log_px,
            p_value_threshold=0.25,
            adf_lags=lags,
            max_pairs=None,
            allow_overlapping_assets=True,
        )
        assert selected
        for res in selected:
            ref = engle_granger_test(
                log_px[res.asset_y].to_numpy(),
                log_px[res.asset_x].to_numpy(),
                max_lags=lags,
                asset_y=res.asset_y,
                asset_x=res.asset_x,
            )
            assert res.beta == pytest.approx(ref.beta, abs=1e-12)
            assert res.adf_stat == pytest.approx(ref.adf_stat, abs=1e-10)
            assert res.p_value == pytest.approx(ref.p_value, abs=1e-12)
            assert res.half_life == pytest.approx(ref.half_life, abs=1e-12)


def test_refresh_tracked_pairs_reserves_open_assets_before_flat_slots() -> None:
    market = generate_cointegrated_market(
        CointegratedMarketConfig(n_assets=6, n_days=120, n_coint_pairs=2, seed=42)
    )
    log_win = np.log(market.prices)
    cols = list(log_win.columns)
    col_to_idx = {c: i for i, c in enumerate(cols)}
    strat = CointegratedPairsTrading(
        formation_window=100,
        formation_interval=20,
        zscore_window=20,
        p_value_threshold=0.99,
        adf_lags=0,
        min_hedge_ratio=0.05,
        max_hedge_ratio=10.0,
        max_pairs=2,
        allow_overlapping_assets=False,
    )
    # Flat slot (0, 2) precedes open slot (0, 1) sharing ASSET_01 (idx 0)
    flat_overlapping = _TrackedPair(
        idx_y=0, idx_x=2, alpha=0.0, beta=1.0, p_value=0.01, half_life=5.0, pos=0, cooldown=True
    )
    open_slot = _TrackedPair(
        idx_y=0, idx_x=1, alpha=0.0, beta=1.0, p_value=0.02, half_life=6.0, pos=1, days_held=3
    )
    kept = strat._refresh_tracked_pairs(log_win, col_to_idx, [flat_overlapping, open_slot])

    assert any(s.pos == 1 and s.canonical_key == (0, 1) for s in kept)
    seen_assets: list[int] = []
    for s in kept:
        seen_assets.extend([s.idx_y, s.idx_x])
    assert len(seen_assets) == len(set(seen_assets))


def test_pairs_rejects_non_finite_prices() -> None:
    market = generate_cointegrated_market(
        CointegratedMarketConfig(n_assets=6, n_days=60, n_coint_pairs=2, seed=7)
    )
    bad = market.prices.copy()
    bad.iloc[10, 2] = np.nan
    strat = CointegratedPairsTrading(formation_window=30, zscore_window=10, max_pairs=2)
    with pytest.raises(ValueError, match="finite strictly positive"):
        strat.generate_weights(bad)
