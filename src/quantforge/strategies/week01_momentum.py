"""Week 01 Strategy: Cross-Sectional Momentum (skip-month long-short baseline)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from quantforge.strategies.base import Strategy


class CrossSectionalMomentum(Strategy):
    """Long top-K / short bottom-K cross-sectional momentum with skip-period lag.

    Computes trailing cumulative return from `t - lookback_days` to `t - skip_days`
    to avoid short-term reversal contamination, then assigns equal dollar-neutral
    weights (+0.5 / top_k long, -0.5 / top_k short) so gross exposure equals 1.0.
    """

    name = "week01_cross_sectional_momentum"

    def __init__(
        self,
        lookback_days: int = 126,
        skip_days: int = 21,
        top_k: int = 5,
    ) -> None:
        if lookback_days <= skip_days:
            raise ValueError("lookback_days must be strictly greater than skip_days")
        if skip_days < 0:
            raise ValueError("skip_days must be non-negative")
        if top_k < 1:
            raise ValueError("top_k must be at least 1")

        self.lookback_days = lookback_days
        self.skip_days = skip_days
        self.top_k = top_k

    def generate_weights(self, prices: pd.DataFrame) -> pd.DataFrame:
        if prices.shape[1] < 2 * self.top_k:
            raise ValueError(
                f"Universe has {prices.shape[1]} assets, need at least {2 * self.top_k} "
                f"for top_k={self.top_k} long/short selection"
            )

        past_end = prices.shift(self.skip_days) if self.skip_days > 0 else prices
        past_start = prices.shift(self.lookback_days)
        signal = (past_end / past_start) - 1.0

        weights = pd.DataFrame(0.0, index=prices.index, columns=prices.columns)
        leg_weight = 0.5 / self.top_k

        for idx in range(len(prices)):
            row = signal.iloc[idx]
            if row.isna().any():
                continue
            order = np.argsort(row.to_numpy())
            short_cols = order[: self.top_k]
            long_cols = order[-self.top_k :]
            weights.iloc[idx, short_cols] = -leg_weight
            weights.iloc[idx, long_cols] = leg_weight

        return weights
