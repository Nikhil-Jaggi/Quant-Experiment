"""Abstract base interface for all QuantForge systematic strategies."""

from __future__ import annotations

from abc import ABC, abstractmethod

import pandas as pd


class Strategy(ABC):
    """Base contract for strategies that map historical prices to target portfolio weights."""

    name: str = "base_strategy"

    @abstractmethod
    def generate_weights(self, prices: pd.DataFrame) -> pd.DataFrame:
        """Return target portfolio weights indexed by date and aligned with `prices.columns`.

        Implementations must be causal: weights at row `t` may only depend on prices
        at or before `t`. The BacktestEngine automatically shifts weights by 1 bar
        for execution to guarantee no lookahead bias.
        """
