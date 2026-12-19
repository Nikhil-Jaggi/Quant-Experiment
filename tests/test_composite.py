import numpy as np
import pandas as pd
import pytest

from quantforge.backtest.engine import BacktestConfig, BacktestEngine
from quantforge.data.cointegrated import CointegratedMarketConfig, generate_cointegrated_market
from quantforge.strategies.base import Strategy
from quantforge.strategies.composite import CompositeStrategy
from quantforge.strategies.week01_momentum import CrossSectionalMomentum
from quantforge.strategies.week02_pairs import CointegratedPairsTrading


class _ConstantWeightStrategy(Strategy):
    def __init__(self, name: str, weights_row: list[float]) -> None:
        self.name = name
        self._row = np.asarray(weights_row, dtype=float)

    def generate_weights(self, prices: pd.DataFrame) -> pd.DataFrame:
        arr = np.tile(self._row, (len(prices), 1))
        return pd.DataFrame(arr, index=prices.index, columns=prices.columns)


def test_composite_strategy_validates_inputs() -> None:
    s1 = _ConstantWeightStrategy("s1", [0.5, -0.5])
    s2 = _ConstantWeightStrategy("s2", [-0.5, 0.5])

    with pytest.raises(ValueError, match="at least one"):
        CompositeStrategy([])
    with pytest.raises(ValueError, match="length"):
        CompositeStrategy([s1, s2], sleeve_weights=[1.0])
    with pytest.raises(ValueError, match="non-negative"):
        CompositeStrategy([s1, s2], sleeve_weights=[1.0, -0.2])
    with pytest.raises(ValueError, match="positive sum"):
        CompositeStrategy([s1, s2], sleeve_weights=[0.0, 0.0])
    with pytest.raises(ValueError, match="max_leverage"):
        CompositeStrategy([s1, s2], max_leverage=0.0)


def test_composite_strategy_nets_opposing_positions_and_caps_leverage() -> None:
    dates = pd.bdate_range("2024-01-01", periods=10)
    prices = pd.DataFrame(
        {"A": np.linspace(100, 110, 10), "B": np.linspace(100, 95, 10)},
        index=dates,
    )
    s1 = _ConstantWeightStrategy("long_a_short_b", [0.8, -0.8])
    s2 = _ConstantWeightStrategy("short_a_long_b", [-0.4, 0.4])

    comp = CompositeStrategy([s1, s2], sleeve_weights=[0.5, 0.5], name="netted")
    w = comp.generate_weights(prices)
    assert np.allclose(w["A"].to_numpy(), 0.2)
    assert np.allclose(w["B"].to_numpy(), -0.2)

    capped = CompositeStrategy(
        [s1, _ConstantWeightStrategy("also_long_a", [0.8, -0.8])],
        sleeve_weights=[1.0, 1.0],
        max_leverage=1.0,
    )
    w_cap = capped.generate_weights(prices)
    assert np.allclose(w_cap.abs().sum(axis=1).to_numpy(), 1.0)


def test_composite_w01_w02_runs_causally_in_backtest_engine() -> None:
    prices = generate_cointegrated_market(
        CointegratedMarketConfig(n_assets=14, n_days=320, n_coint_pairs=4, seed=42)
    ).prices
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
    blend = CompositeStrategy([w01, w02], sleeve_weights=[0.5, 0.5], name="w01_w02_blend")

    t_cut = 250
    full_w = blend.generate_weights(prices)
    trunc_w = blend.generate_weights(prices.iloc[:t_cut])
    assert np.allclose(full_w.iloc[:t_cut].to_numpy(), trunc_w.to_numpy(), atol=1e-12)

    res = BacktestEngine(BacktestConfig(cost_bps=5.0, slippage_bps=2.0)).run(prices, blend)
    assert res.summary()["strategy"] == "w01_w02_blend"
    assert res.annual_turnover > 0.0


def test_composite_vol_targeting_and_drawdown_breaker_are_strictly_causal() -> None:
    prices = generate_cointegrated_market(
        CointegratedMarketConfig(n_assets=12, n_days=260, n_coint_pairs=4, seed=19)
    ).prices
    s1 = _ConstantWeightStrategy("s1", [0.4 if i % 2 == 0 else -0.4 for i in range(12)])
    s2 = _ConstantWeightStrategy("s2", [-0.1 if i % 2 == 0 else 0.1 for i in range(12)])

    comp = CompositeStrategy(
        [s1, s2],
        sleeve_weights=[0.5, 0.5],
        max_leverage=1.2,
        target_vol=0.06,
        vol_scale_lookback=21,
        vol_rebalance_every=5,
        max_drawdown_limit=-0.03,
        drawdown_scale=0.5,
        name="risk_controlled_blend",
    )

    t_cut = 180
    full_w = comp.generate_weights(prices)
    trunc_w = comp.generate_weights(prices.iloc[:t_cut])
    assert np.allclose(full_w.iloc[:t_cut].to_numpy(), trunc_w.to_numpy(), atol=1e-12)
    assert np.allclose(full_w.iloc[:21].to_numpy(), 0.0)
    assert (full_w.abs().sum(axis=1) <= 1.2 + 1e-12).all()

    with pytest.raises(ValueError, match="target_vol"):
        CompositeStrategy([s1], target_vol=0.0)
    with pytest.raises(ValueError, match="vol_scale_lookback"):
        CompositeStrategy([s1], vol_scale_lookback=1)
    with pytest.raises(ValueError, match="vol_rebalance_every"):
        CompositeStrategy([s1], vol_rebalance_every=0)
