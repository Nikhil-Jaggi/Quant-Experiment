import numpy as np
import pandas as pd
import pytest

from quantforge.backtest.engine import BacktestConfig, BacktestEngine
from quantforge.backtest.validation import (
    estimate_breakeven_total_bps,
    parameter_stability_grid,
    run_cost_sensitivity_sweep,
    walk_forward_validate,
)
from quantforge.data.regimes import DEFAULT_REGIMES, build_multi_regime_prices
from quantforge.data.synthetic import MarketConfig, generate_correlated_market
from quantforge.strategies.week01_momentum import CrossSectionalMomentum


def test_multi_regime_prices_deterministic_and_bounded() -> None:
    px1, b1 = build_multi_regime_prices(n_assets=12, seed=42)
    px2, b2 = build_multi_regime_prices(n_assets=12, seed=42)

    assert px1.shape == (756, 12)
    assert np.allclose(px1.to_numpy(), px2.to_numpy())
    assert b1 == b2
    assert set(b1.keys()) == {r.key for r in DEFAULT_REGIMES}
    assert (px1 > 0.0).all().all()


def test_cost_sensitivity_sweep_and_breakeven() -> None:
    prices, _ = build_multi_regime_prices(n_assets=20, seed=42)
    strat = CrossSectionalMomentum(lookback_days=126, skip_days=21, top_k=5, rebalance_every=10)
    rows = run_cost_sensitivity_sweep(
        prices,
        {"mom": strat},
        [(0.0, 0.0), (5.0, 2.0), (20.0, 10.0)],
    )
    assert len(rows) == 3
    assert rows[0].cagr > rows[1].cagr > rows[2].cagr

    be_bps = estimate_breakeven_total_bps(prices, strat)
    assert be_bps is not None and be_bps > 0.0
    zero_res = BacktestEngine(BacktestConfig(cost_bps=be_bps, slippage_bps=0.0)).run(prices, strat)
    assert abs(float(zero_res.net_returns.mean())) < 1e-10


def test_walk_forward_validate_produces_contiguous_oos_folds() -> None:
    prices, _ = build_multi_regime_prices(n_assets=20, seed=42)
    grid = [
        {"lookback_days": 63, "skip_days": 10, "rebalance_every": 10},
        {"lookback_days": 126, "skip_days": 21, "rebalance_every": 10},
    ]
    wf = walk_forward_validate(
        prices,
        param_grid=grid,
        strategy_factory=lambda p: CrossSectionalMomentum(top_k=5, rank_buffer=2, **p),
        initial_train_bars=252,
        test_bars=126,
        warmup_bars=130,
    )
    assert len(wf.folds) == 4
    assert len(wf.oos_returns) == 756 - 252
    assert wf.oos_returns.index.equals(prices.index[252:])
    assert sum(wf.param_selection_counts.values()) == len(wf.folds)


def test_parameter_stability_grid_and_validation_errors() -> None:
    market = generate_correlated_market(MarketConfig(n_assets=14, n_days=300, seed=7))
    grid = [
        {"lookback_days": 63, "skip_days": 10, "rebalance_every": 5},
        {"lookback_days": 126, "skip_days": 21, "rebalance_every": 10},
    ]
    rows = parameter_stability_grid(
        market.prices,
        param_grid=grid,
        strategy_factory=lambda p: CrossSectionalMomentum(top_k=3, **p),
        warmup_bars=126,
    )
    assert len(rows) == 2
    assert all("sharpe" in r and "annual_turnover" in r for r in rows)

    with pytest.raises(ValueError, match="param_grid"):
        walk_forward_validate(market.prices, [], lambda p: CrossSectionalMomentum(**p))


def test_backtest_engine_and_validation_edge_cases() -> None:
    with pytest.raises(ValueError, match="cost_bps"):
        BacktestConfig(cost_bps=-1.0)
    with pytest.raises(ValueError, match="slippage_bps"):
        BacktestConfig(slippage_bps=-0.5)

    dates = pd.RangeIndex(120)
    rng = np.random.default_rng(11)
    px = pd.DataFrame(
        100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, size=(120, 8)), axis=0)),
        index=dates,
        columns=[f"A{i}" for i in range(8)],
    )
    wf = walk_forward_validate(
        px,
        param_grid=[{"lookback_days": 20, "skip_days": 2}],
        strategy_factory=lambda p: CrossSectionalMomentum(top_k=2, **p),
        initial_train_bars=60,
        test_bars=30,
        warmup_bars=25,
    )
    assert wf.folds[0].train_start == "0"
    assert len(wf.folds) == 2

    with pytest.raises(ValueError, match="warmup_bars"):
        parameter_stability_grid(
            px,
            [{"lookback_days": 20, "skip_days": 2}],
            lambda p: CrossSectionalMomentum(top_k=2, **p),
            warmup_bars=120,
        )

    bad_px = px.copy()
    bad_px.iloc[5, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        BacktestEngine().run(bad_px, CrossSectionalMomentum(lookback_days=20, skip_days=2, top_k=2))
