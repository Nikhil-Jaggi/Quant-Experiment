"""Multi-strategy sleeve combiner with internal position netting and optional risk controls."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from quantforge.risk.controls import (
    CausalDrawdownBreaker,
    compute_vol_target_scalar,
    validate_drawdown_params,
)
from quantforge.strategies.base import Strategy


class CompositeStrategy(Strategy):
    """Combine multiple strategy sleeves into a single netted target-weight portfolio.

    Netting opposing positions across orthogonal sleeves (e.g., cross-sectional
    momentum + cointegrated pairs) prior to execution preserves causal 1-bar lag
    semantics while eliminating unnecessary round-trip turnover on overlapping tickers.
    Optionally applies causal portfolio volatility targeting (`target_vol`) and a
    causal drawdown circuit-breaker (`max_drawdown_limit`) on the netted book.
    """

    name = "composite_strategy"

    def __init__(
        self,
        strategies: Sequence[Strategy],
        sleeve_weights: Sequence[float] | None = None,
        max_leverage: float | None = None,
        target_vol: float | None = None,
        vol_scale_lookback: int = 21,
        vol_rebalance_every: int = 1,
        max_drawdown_limit: float | None = None,
        drawdown_scale: float = 0.50,
        drawdown_recovery: float | None = None,
        estimated_cost_bps: float = 7.0,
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
        if target_vol is not None and target_vol <= 0.0:
            raise ValueError("target_vol must be strictly positive when provided")
        if vol_scale_lookback < 2:
            raise ValueError("vol_scale_lookback must be at least 2")
        if vol_rebalance_every < 1:
            raise ValueError("vol_rebalance_every must be at least 1")

        resolved_recovery = validate_drawdown_params(
            max_drawdown_limit=max_drawdown_limit,
            drawdown_scale=drawdown_scale,
            drawdown_recovery=drawdown_recovery,
            estimated_cost_bps=estimated_cost_bps,
        )

        self.strategies = list(strategies)
        self.sleeve_weights = weights
        self.max_leverage = max_leverage
        self.target_vol = target_vol
        self.vol_scale_lookback = vol_scale_lookback
        self.vol_rebalance_every = vol_rebalance_every
        self.max_drawdown_limit = max_drawdown_limit
        self.drawdown_scale = drawdown_scale
        self.drawdown_recovery = resolved_recovery
        self.estimated_cost_bps = estimated_cost_bps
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

        if self.target_vol is None and self.max_drawdown_limit is None:
            if self.max_leverage is not None:
                gross = blended.abs().sum(axis=1)
                scale = (self.max_leverage / gross).where(gross > self.max_leverage, 1.0)
                blended = blended.mul(scale, axis=0)
            return blended

        n_bars = len(prices)
        base_arr = blended.to_numpy(dtype=float)
        ret_arr = prices.pct_change().fillna(0.0).to_numpy(dtype=float)
        weights_arr = np.zeros_like(base_arr)

        breaker = CausalDrawdownBreaker(
            max_drawdown_limit=self.max_drawdown_limit,
            drawdown_scale=self.drawdown_scale,
            drawdown_recovery=self.drawdown_recovery,
            estimated_cost_bps=self.estimated_cost_bps,
        )
        lev_cap = self.max_leverage if self.max_leverage is not None else 1.5
        last_vol_scalar = 1.0

        for idx in range(n_bars):
            dd_scale = breaker.update_step(weights_arr, ret_arr, idx)
            row_w = base_arr[idx].copy()

            if self.target_vol is not None:
                if idx < self.vol_scale_lookback:
                    weights_arr[idx] = 0.0
                    continue
                if (idx - self.vol_scale_lookback) % self.vol_rebalance_every == 0:
                    v_start = idx - self.vol_scale_lookback + 1
                    port_hist = ret_arr[v_start : idx + 1] @ row_w
                    last_vol_scalar = compute_vol_target_scalar(
                        port_hist, self.target_vol, lev_cap
                    )
                row_w = row_w * last_vol_scalar

            if self.max_leverage is not None:
                gross = float(np.abs(row_w).sum())
                if gross > self.max_leverage:
                    row_w *= self.max_leverage / gross

            weights_arr[idx] = row_w * dd_scale

        return pd.DataFrame(weights_arr, index=prices.index, columns=prices.columns)
