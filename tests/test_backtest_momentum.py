import numpy as np
import pandas as pd
import pytest

from quantforge.backtest.engine import BacktestConfig, BacktestEngine
from quantforge.data.synthetic import MarketConfig, generate_correlated_market
from quantforge.strategies.benchmark import BuyAndHoldBenchmark
from quantforge.strategies.week01_momentum import CrossSectionalMomentum


def test_cross_sectional_momentum_weights_are_dollar_neutral() -> None:
    market = generate_correlated_market(MarketConfig(n_assets=16, n_days=260, seed=7))
    strategy = CrossSectionalMomentum(lookback_days=63, skip_days=10, top_k=4)
    weights = strategy.generate_weights(market.prices)

    # Warmup period should have zero weights
    assert np.allclose(weights.iloc[:63].to_numpy(), 0.0)

    # Active period should be dollar-neutral with gross exposure = 1.0
    active = weights.iloc[63:]
    assert np.allclose(active.sum(axis=1).to_numpy(), 0.0, atol=1e-12)
    assert np.allclose(active.abs().sum(axis=1).to_numpy(), 1.0, atol=1e-12)


def test_backtest_engine_applies_costs_and_next_bar_lag() -> None:
    market = generate_correlated_market(MarketConfig(n_assets=16, n_days=300, seed=42))
    strategy = CrossSectionalMomentum(lookback_days=63, skip_days=10, top_k=4)

    zero_cost = BacktestEngine(BacktestConfig(cost_bps=0.0, slippage_bps=0.0)).run(
        market.prices, strategy
    )
    with_cost = BacktestEngine(BacktestConfig(cost_bps=5.0, slippage_bps=2.0)).run(
        market.prices, strategy
    )

    assert with_cost.equity_curve.iloc[-1] < zero_cost.equity_curve.iloc[-1]
    assert with_cost.annual_turnover > 0.0
    summary = with_cost.summary()
    assert summary["strategy"] == "week01_cross_sectional_momentum"


def test_momentum_validates_parameters() -> None:
    with pytest.raises(ValueError, match="lookback_days"):
        CrossSectionalMomentum(lookback_days=21, skip_days=21)
    with pytest.raises(ValueError, match="rebalance_every"):
        CrossSectionalMomentum(rebalance_every=0)
    with pytest.raises(ValueError, match="rank_buffer"):
        CrossSectionalMomentum(rank_buffer=-1)
    with pytest.raises(ValueError, match="max_drawdown_limit"):
        CrossSectionalMomentum(max_drawdown_limit=0.05)
    with pytest.raises(ValueError, match="drawdown_recovery"):
        CrossSectionalMomentum(max_drawdown_limit=-0.05, drawdown_recovery=-0.08)


def test_refined_momentum_is_strictly_causal() -> None:
    market = generate_correlated_market(MarketConfig(n_assets=16, n_days=300, seed=42))
    strategy = CrossSectionalMomentum(
        lookback_days=63,
        skip_days=10,
        top_k=4,
        rebalance_every=5,
        rank_buffer=2,
        vol_lookback=20,
        target_vol=0.06,
        max_drawdown_limit=-0.04,
        drawdown_scale=0.5,
    )
    t_cut = 220
    full_weights = strategy.generate_weights(market.prices)
    truncated_weights = strategy.generate_weights(market.prices.iloc[:t_cut])

    assert np.allclose(
        full_weights.iloc[:t_cut].to_numpy(),
        truncated_weights.to_numpy(),
        atol=1e-12,
    )


def test_rebalance_cadence_and_hysteresis_reduce_turnover() -> None:
    market = generate_correlated_market(MarketConfig(n_assets=20, n_days=400, seed=42))
    engine = BacktestEngine()
    daily = CrossSectionalMomentum(lookback_days=63, skip_days=10, top_k=5)
    refined = CrossSectionalMomentum(
        lookback_days=63,
        skip_days=10,
        top_k=5,
        rebalance_every=10,
        rank_buffer=2,
    )
    res_daily = engine.run(market.prices, daily)
    res_refined = engine.run(market.prices, refined)

    assert res_refined.annual_turnover < 0.35 * res_daily.annual_turnover
    active_w = refined.generate_weights(market.prices).iloc[63:]
    assert np.allclose(active_w.sum(axis=1).to_numpy(), 0.0, atol=1e-12)


def test_inverse_vol_and_target_vol_scaling() -> None:
    market = generate_correlated_market(MarketConfig(n_assets=16, n_days=260, seed=19))
    strategy = CrossSectionalMomentum(
        lookback_days=63,
        skip_days=10,
        top_k=4,
        rebalance_every=5,
        vol_lookback=20,
        target_vol=0.05,
        max_leverage=1.25,
    )
    weights = strategy.generate_weights(market.prices)
    active = weights.iloc[63:]
    assert np.allclose(active.sum(axis=1).to_numpy(), 0.0, atol=1e-12)
    assert (active.abs().sum(axis=1) <= 1.25 + 1e-12).all()


def test_drawdown_circuit_breaker_throttles_exposure_on_reversal() -> None:
    # Construct deterministic prices where top-2 winners crash sharply after day 40
    n_days = 90
    dates = pd.bdate_range("2024-01-01", periods=n_days)
    data = {}
    for i in range(8):
        rets = np.full(n_days, 0.001)
        if i < 2:
            rets[:40] = 0.012  # clear initial winners
            rets[40:55] = -0.025  # sharp momentum reversal -> triggers breaker
        elif i >= 6:
            rets[:40] = -0.010  # clear initial laggards
            rets[40:55] = 0.020  # short squeeze
        data[f"A{i}"] = 100.0 * np.cumprod(1.0 + rets)
    prices = pd.DataFrame(data, index=dates)

    unprotected = CrossSectionalMomentum(lookback_days=20, skip_days=1, top_k=2, rebalance_every=1)
    protected = CrossSectionalMomentum(
        lookback_days=20,
        skip_days=1,
        top_k=2,
        rebalance_every=1,
        max_drawdown_limit=-0.03,
        drawdown_scale=0.25,
        drawdown_recovery=-0.01,
    )
    w_unp = unprotected.generate_weights(prices)
    w_pro = protected.generate_weights(prices)

    gross_unp = w_unp.abs().sum(axis=1)
    gross_pro = w_pro.abs().sum(axis=1)
    assert (gross_unp.iloc[25:] > 0.99).all()
    assert (gross_pro.iloc[42:55] < 0.30).any()


def test_buy_and_hold_benchmark_weights_sum_to_one() -> None:
    market = generate_correlated_market(MarketConfig(n_assets=10, n_days=60, seed=11))
    bench = BuyAndHoldBenchmark()
    weights = bench.generate_weights(market.prices)
    assert np.allclose(weights.sum(axis=1).to_numpy(), 1.0, atol=1e-12)
    result = BacktestEngine().run(market.prices, bench)
    assert result.strategy_name == "benchmark_buy_and_hold"
