"""Market data generation, loading, and validation utilities."""

from quantforge.data.regimes import DEFAULT_REGIMES, RegimeSpec, build_multi_regime_prices
from quantforge.data.synthetic import MarketConfig, SyntheticMarket, generate_correlated_market

__all__ = [
    "DEFAULT_REGIMES",
    "MarketConfig",
    "RegimeSpec",
    "SyntheticMarket",
    "build_multi_regime_prices",
    "generate_correlated_market",
]
