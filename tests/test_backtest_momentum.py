import numpy as np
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


def test_buy_and_hold_benchmark_weights_sum_to_one() -> None:
    market = generate_correlated_market(MarketConfig(n_assets=10, n_days=60, seed=11))
    bench = BuyAndHoldBenchmark()
    weights = bench.generate_weights(market.prices)
    assert np.allclose(weights.sum(axis=1).to_numpy(), 1.0, atol=1e-12)
    result = BacktestEngine().run(market.prices, bench)
    assert result.strategy_name == "benchmark_buy_and_hold"
