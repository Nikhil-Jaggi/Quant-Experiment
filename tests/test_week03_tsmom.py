import numpy as np
import pandas as pd
import pytest

from quantforge.backtest.engine import BacktestConfig, BacktestEngine
from quantforge.data.regimes import build_multi_regime_prices
from quantforge.data.synthetic import MarketConfig, generate_correlated_market
from quantforge.strategies.composite import CompositeStrategy
from quantforge.strategies.week01_momentum import CrossSectionalMomentum
from quantforge.strategies.week02_pairs import CointegratedPairsTrading
from quantforge.strategies.week03_tsmom import TimeSeriesMomentum


def test_tsmom_baseline_captures_directional_net_exposure() -> None:
    n_days = 160
    dates = pd.bdate_range("2024-01-01", periods=n_days)
    rng = np.random.default_rng(11)
    # All assets drift upward -> TSMOM should hold positive net exposure
    up_rets = 0.002 + rng.normal(0.0, 0.006, size=(n_days, 6))
    up_prices = pd.DataFrame(
        100.0 * np.cumprod(1.0 + up_rets, axis=0),
        index=dates,
        columns=[f"A{i}" for i in range(6)],
    )
    strat = TimeSeriesMomentum(lookback_days=63, vol_lookback=20, max_leverage=1.5)
    w_up = strat.generate_weights(up_prices)
    assert np.allclose(w_up.iloc[:63].to_numpy(), 0.0)
    assert (w_up.iloc[63:].sum(axis=1) > 0.2).all()

    # All assets drift downward -> TSMOM should flip net short
    down_rets = -0.002 + rng.normal(0.0, 0.006, size=(n_days, 6))
    down_prices = pd.DataFrame(
        100.0 * np.cumprod(1.0 + down_rets, axis=0),
        index=dates,
        columns=[f"A{i}" for i in range(6)],
    )
    w_down = strat.generate_weights(down_prices)
    assert (w_down.iloc[63:].sum(axis=1) < -0.2).all()


def test_tsmom_validates_parameters() -> None:
    with pytest.raises(ValueError, match="lookback_days"):
        TimeSeriesMomentum(lookback_days=[])
    with pytest.raises(ValueError, match="strictly greater than skip_days"):
        TimeSeriesMomentum(lookback_days=21, skip_days=21)
    with pytest.raises(ValueError, match="unique"):
        TimeSeriesMomentum(lookback_days=[63, 63])
    with pytest.raises(ValueError, match="horizon_weights"):
        TimeSeriesMomentum(lookback_days=[21, 63], horizon_weights=[1.0])
    with pytest.raises(ValueError, match="vol_lookback"):
        TimeSeriesMomentum(vol_lookback=1)
    with pytest.raises(ValueError, match="exit_threshold"):
        TimeSeriesMomentum(entry_threshold=0.5, exit_threshold=0.8)
    with pytest.raises(ValueError, match="rebalance_every"):
        TimeSeriesMomentum(rebalance_every=0)
    with pytest.raises(ValueError, match="min_weight_change"):
        TimeSeriesMomentum(min_weight_change=-0.01)
    with pytest.raises(ValueError, match="max_leverage"):
        TimeSeriesMomentum(max_leverage=0.0)
    with pytest.raises(ValueError, match="max_drawdown_limit"):
        TimeSeriesMomentum(max_drawdown_limit=0.05)


def test_refined_tsmom_is_strictly_causal() -> None:
    prices, _ = build_multi_regime_prices(n_assets=12, seed=42)
    strategy = TimeSeriesMomentum(
        lookback_days=(21, 63, 126),
        horizon_weights=(0.25, 0.35, 0.40),
        skip_days=5,
        vol_lookback=40,
        vol_ewma=True,
        asset_vol_target=0.18,
        continuous_signal=True,
        signal_scale=1.25,
        entry_threshold=0.30,
        exit_threshold=0.10,
        rebalance_every=5,
        min_weight_change=0.01,
        max_asset_weight=0.20,
        target_vol=0.08,
        vol_scale_lookback=21,
        max_leverage=1.5,
        max_drawdown_limit=-0.06,
        drawdown_scale=0.50,
    )
    t_cut = 320
    full_w = strategy.generate_weights(prices)
    trunc_w = strategy.generate_weights(prices.iloc[:t_cut])

    assert np.allclose(full_w.iloc[:126].to_numpy(), 0.0)
    assert np.allclose(full_w.iloc[:t_cut].to_numpy(), trunc_w.to_numpy(), atol=1e-12)
    assert (full_w.abs().sum(axis=1) <= 1.5 + 1e-12).all()


def test_inverse_vol_sizing_gives_larger_weight_to_lower_vol_asset() -> None:
    n_days = 120
    dates = pd.bdate_range("2024-01-01", periods=n_days)
    rng = np.random.default_rng(7)
    low_vol_ret = 0.003 + rng.normal(0.0, 0.004, size=n_days)
    high_vol_ret = 0.005 + rng.normal(0.0, 0.020, size=n_days)
    prices = pd.DataFrame(
        {
            "LOW_VOL": 100.0 * np.cumprod(1.0 + low_vol_ret),
            "HIGH_VOL": 100.0 * np.cumprod(1.0 + high_vol_ret),
        },
        index=dates,
    )
    strat = TimeSeriesMomentum(
        lookback_days=42,
        vol_lookback=30,
        asset_vol_target=0.10,
        max_leverage=2.0,
    )
    w = strat.generate_weights(prices).iloc[-1]
    assert w["LOW_VOL"] > 0.0 and w["HIGH_VOL"] > 0.0
    assert w["LOW_VOL"] > 2.0 * w["HIGH_VOL"]


def test_cadence_and_hysteresis_cut_turnover_and_respect_long_only() -> None:
    market = generate_correlated_market(MarketConfig(n_assets=16, n_days=400, seed=42))
    engine = BacktestEngine()

    daily = TimeSeriesMomentum(lookback_days=126, vol_lookback=60, rebalance_every=1)
    buffered = TimeSeriesMomentum(
        lookback_days=(21, 63, 126),
        vol_lookback=40,
        vol_ewma=True,
        continuous_signal=True,
        entry_threshold=0.35,
        exit_threshold=0.10,
        rebalance_every=10,
        min_weight_change=0.015,
        target_vol=0.08,
        max_leverage=1.4,
    )
    res_daily = engine.run(market.prices, daily)
    res_buf = engine.run(market.prices, buffered)
    assert res_buf.annual_turnover < 0.65 * res_daily.annual_turnover
    assert (buffered.generate_weights(market.prices).abs().sum(axis=1) <= 1.4 + 1e-12).all()

    long_only = TimeSeriesMomentum(
        lookback_days=(21, 63, 126),
        vol_lookback=40,
        allow_short=False,
        rebalance_every=5,
    )
    w_lo = long_only.generate_weights(market.prices)
    assert (w_lo >= -1e-12).all().all()


def test_drawdown_circuit_breaker_throttles_trend_reversal_loss() -> None:
    n_days = 100
    dates = pd.bdate_range("2024-01-01", periods=n_days)
    rets = np.full((n_days, 4), 0.008)
    rets[45:65, :] = -0.022  # sharp trend reversal across all assets
    prices = pd.DataFrame(
        100.0 * np.cumprod(1.0 + rets, axis=0),
        index=dates,
        columns=[f"A{i}" for i in range(4)],
    )

    unprotected = TimeSeriesMomentum(
        lookback_days=20,
        vol_lookback=15,
        asset_vol_target=0.20,
        rebalance_every=1,
        max_leverage=1.5,
    )
    protected = TimeSeriesMomentum(
        lookback_days=20,
        vol_lookback=15,
        asset_vol_target=0.20,
        rebalance_every=1,
        max_leverage=1.5,
        max_drawdown_limit=-0.03,
        drawdown_scale=0.25,
        drawdown_recovery=-0.01,
    )
    gross_unp = unprotected.generate_weights(prices).abs().sum(axis=1)
    gross_pro = protected.generate_weights(prices).abs().sum(axis=1)

    assert (gross_unp.iloc[25:55] > 0.8).all()
    assert (gross_pro.iloc[47:65] < 0.45).any()


def test_backtest_and_three_sleeve_composite_blend() -> None:
    prices, _ = build_multi_regime_prices(n_assets=16, seed=42)
    w01 = CrossSectionalMomentum(
        lookback_days=63,
        skip_days=10,
        top_k=4,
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
        vol_lookback=40,
        vol_ewma=True,
        continuous_signal=True,
        rebalance_every=5,
        target_vol=0.08,
        max_drawdown_limit=-0.06,
    )
    all_weather = CompositeStrategy(
        strategies=[w01, w02, w03],
        sleeve_weights=[0.4, 0.3, 0.3],
        max_leverage=1.5,
        name="all_weather_w01_w02_w03",
    )

    t_cut = 300
    full_w = all_weather.generate_weights(prices)
    trunc_w = all_weather.generate_weights(prices.iloc[:t_cut])
    assert np.allclose(full_w.iloc[:t_cut].to_numpy(), trunc_w.to_numpy(), atol=1e-12)

    res = BacktestEngine(BacktestConfig(cost_bps=5.0, slippage_bps=2.0)).run(prices, all_weather)
    assert res.summary()["strategy"] == "all_weather_w01_w02_w03"
    assert res.annual_turnover > 0.0
