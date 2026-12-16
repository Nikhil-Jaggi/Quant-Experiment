"""Multi-strategy sleeve combiner with internal position netting."""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

from quantforge.strategies.base import Strategy


class CompositeStrategy(Strategy):
    """Combine multiple strategy sleeves into a single netted target-weight portfolio.

    Netting opposing positions across orthogonal sleeves (e.g., cross-sectional
    momentum + cointegrated pairs) prior to execution preserves causal 1-bar lag
    semantics while eliminating unnecessary round-trip turnover on overlapping tickers.
    """

    name = "composite_strategy"

    def __init__(
        self,
        strategies: Sequence[Strategy],
        sleeve_weights: Sequence[float] | None = None,
        max_leverage: float | None = None,
        name: str | None = None,
    ) -> None:
        if not strategies:
            raise ValueError("strategies must contain at least one Strategy instance")

        n_sleeves = len(strategies)
        if sleeve_weights is None:
            weights = [1.0 / n_sleeves] * n_sleeves
        else:
            if len(sleeve_weights) != n_sleeves:
                raise ValueError("sleeve_weights length must match strategies length")
            weights = [float(w) for w in sleeve_weights]
            if any(w < 0.0 for w in weights):
                raise ValueError("sleeve_weights must be non-negative")
            if sum(weights) <= 0.0:
                raise ValueError("sleeve_weights must have a strictly positive sum")

        if max_leverage is not None and max_leverage <= 0.0:
            raise ValueError("max_leverage must be strictly positive when provided")

        self.strategies = list(strategies)
        self.sleeve_weights = weights
        self.max_leverage = max_leverage
        if name is not None:
            self.name = name

    def generate_weights(self, prices: pd.DataFrame) -> pd.DataFrame:
        blended: pd.DataFrame | None = None
        for strat, alloc in zip(self.strategies, self.sleeve_weights, strict=True):
            if alloc == 0.0:
                continue
            w = strat.generate_weights(prices)
            if list(w.columns) != list(prices.columns) or not w.index.equals(prices.index):
                raise ValueError(
                    f"Sleeve {strat.name!r} weights do not match prices index and columns"
                )
            scaled = w * alloc
            blended = scaled if blended is None else blended.add(scaled, fill_value=0.0)

        if blended is None:
            return pd.DataFrame(0.0, index=prices.index, columns=prices.columns)

        if self.max_leverage is not None:
            gross = blended.abs().sum(axis=1)
            scale = (self.max_leverage / gross).where(gross > self.max_leverage, 1.0)
            blended = blended.mul(scale, axis=0)

        return blended
