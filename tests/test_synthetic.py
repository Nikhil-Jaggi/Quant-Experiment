import numpy as np
import pytest

from quantforge.data.synthetic import MarketConfig, generate_correlated_market


def test_generate_correlated_market_is_deterministic() -> None:
    cfg = MarketConfig(n_assets=10, n_days=120, seed=123)
    m1 = generate_correlated_market(cfg)
    m2 = generate_correlated_market(cfg)

    assert m1.prices.shape == (120, 10)
    assert m1.returns.shape == (120, 10)
    assert np.allclose(m1.prices.to_numpy(), m2.prices.to_numpy())
    assert (m1.prices.iloc[0] == 100.0).all()
    assert (m1.prices > 0.0).all().all()


def test_generate_correlated_market_validates_inputs() -> None:
    with pytest.raises(ValueError, match="n_assets"):
        generate_correlated_market(MarketConfig(n_assets=1))

    with pytest.raises(ValueError, match="market_correlation"):
        generate_correlated_market(MarketConfig(market_correlation=1.0))
