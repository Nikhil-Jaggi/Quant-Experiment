"""Buy-and-hold market benchmark (S&P-style equal-weight index holding)."""

from __future__ import annotations

import pandas as pd

from quantforge.strategies.base import Strategy


class BuyAndHoldBenchmark(Strategy):
    """Fully-invested equal-weight buy-and-hold benchmark across the asset universe."""

    name = "benchmark_buy_and_hold"

    def generate_weights(self, prices: pd.DataFrame) -> pd.DataFrame:
        n_assets = prices.shape[1]
        if n_assets < 1:
            raise ValueError("prices must contain at least one asset")
        return pd.DataFrame(1.0 / n_assets, index=prices.index, columns=prices.columns)
