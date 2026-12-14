"""Week 01 Strategy: Cross-Sectional Momentum (baseline & risk-controlled refinements)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from quantforge.risk.metrics import TRADING_DAYS_PER_YEAR
from quantforge.strategies.base import Strategy


class CrossSectionalMomentum(Strategy):
    """Long top-K / short bottom-K cross-sectional momentum with skip-period lag.

    Supports both the equal-weighted daily-rebalanced baseline and institutional
    refinements:
    - Periodic rebalancing (`rebalance_every`) and rank-buffer hysteresis (`rank_buffer`)
      to curb turnover and transaction-cost drag.
    - Inverse-volatility leg sizing (`vol_lookback`) so volatile names do not
      dominate portfolio risk.
    - Causal portfolio volatility targeting (`target_vol`, `vol_scale_lookback`,
      `max_leverage`) to stabilize risk across regimes.
    - Causal drawdown circuit-breaker (`max_drawdown_limit`, `drawdown_scale`,
      `drawdown_recovery`) to throttle gross exposure during momentum crashes.
    """

    name = "week01_cross_sectional_momentum"

    def __init__(
        self,
        lookback_days: int = 126,
        skip_days: int = 21,
        top_k: int = 5,
        rebalance_every: int = 1,
        rank_buffer: int = 0,
        vol_lookback: int | None = None,
        target_vol: float | None = None,
        vol_scale_lookback: int = 21,
        max_leverage: float = 1.5,
        max_drawdown_limit: float | None = None,
        drawdown_scale: float = 0.25,
        drawdown_recovery: float | None = None,
        estimated_cost_bps: float = 7.0,
        name: str | None = None,
    ) -> None:
        if lookback_days <= skip_days:
            raise ValueError("lookback_days must be strictly greater than skip_days")
        if skip_days < 0:
            raise ValueError("skip_days must be non-negative")
        if top_k < 1:
            raise ValueError("top_k must be at least 1")
        if rebalance_every < 1:
            raise ValueError("rebalance_every must be at least 1")
        if rank_buffer < 0:
            raise ValueError("rank_buffer must be non-negative")
        if vol_lookback is not None and vol_lookback < 2:
            raise ValueError("vol_lookback must be at least 2 when provided")
        if target_vol is not None and target_vol <= 0.0:
            raise ValueError("target_vol must be strictly positive when provided")
        if vol_scale_lookback < 2:
            raise ValueError("vol_scale_lookback must be at least 2")
        if max_leverage <= 0.0:
            raise ValueError("max_leverage must be strictly positive")
        if max_drawdown_limit is not None and not (-1.0 < max_drawdown_limit < 0.0):
            raise ValueError("max_drawdown_limit must be in (-1.0, 0.0)")
        if not (0.0 <= drawdown_scale <= 1.0):
            raise ValueError("drawdown_scale must be in [0.0, 1.0]")
        if drawdown_recovery is not None:
            if max_drawdown_limit is None:
                if not (-1.0 < drawdown_recovery <= 0.0):
                    raise ValueError("drawdown_recovery must be in (-1.0, 0.0]")
            elif not (max_drawdown_limit < drawdown_recovery <= 0.0):
                raise ValueError(
                    "drawdown_recovery must be strictly greater than max_drawdown_limit and <= 0.0"
                )
        if estimated_cost_bps < 0.0:
            raise ValueError("estimated_cost_bps must be non-negative")

        self.lookback_days = lookback_days
        self.skip_days = skip_days
        self.top_k = top_k
        self.rebalance_every = rebalance_every
        self.rank_buffer = rank_buffer
        self.vol_lookback = vol_lookback
        self.target_vol = target_vol
        self.vol_scale_lookback = vol_scale_lookback
        self.max_leverage = max_leverage
        self.max_drawdown_limit = max_drawdown_limit
        self.drawdown_scale = drawdown_scale
        self.drawdown_recovery = (
            drawdown_recovery
            if drawdown_recovery is not None
            else (0.5 * max_drawdown_limit if max_drawdown_limit is not None else None)
        )
        self.estimated_cost_bps = estimated_cost_bps
        if name is not None:
            self.name = name

    def _select_legs(
        self,
        scores: np.ndarray,
        prev_longs: set[int],
        prev_shorts: set[int],
    ) -> tuple[set[int], set[int]]:
        n_assets = len(scores)
        order = np.argsort(scores, kind="mergesort")
        if self.rank_buffer == 0 or (not prev_longs and not prev_shorts):
            return set(order[-self.top_k :].tolist()), set(order[: self.top_k].tolist())

        ranks = np.empty(n_assets, dtype=int)
        ranks[order] = np.arange(n_assets)

        long_cutoff = n_assets - (self.top_k + self.rank_buffer)
        short_cutoff = self.top_k + self.rank_buffer

        longs = {idx for idx in prev_longs if ranks[idx] >= long_cutoff}
        shorts = {idx for idx in prev_shorts if ranks[idx] < short_cutoff}

        for idx in order[::-1]:
            i = int(idx)
            if len(longs) >= self.top_k:
                break
            if i not in longs and i not in shorts:
                longs.add(i)

        for idx in order:
            i = int(idx)
            if len(shorts) >= self.top_k:
                break
            if i not in shorts and i not in longs:
                shorts.add(i)

        return longs, shorts

    def _compute_base_weights(
        self,
        n_assets: int,
        longs: set[int],
        shorts: set[int],
        asset_vols: np.ndarray | None,
    ) -> np.ndarray:
        weights = np.zeros(n_assets, dtype=float)
        long_idx = sorted(longs)
        short_idx = sorted(shorts)

        if asset_vols is None:
            leg_weight = 0.5 / self.top_k
            weights[long_idx] = leg_weight
            weights[short_idx] = -leg_weight
            return weights

        safe_vols = np.clip(asset_vols, 1e-4, None)
        inv_long = 1.0 / safe_vols[long_idx]
        inv_short = 1.0 / safe_vols[short_idx]
        weights[long_idx] = 0.5 * (inv_long / inv_long.sum())
        weights[short_idx] = -0.5 * (inv_short / inv_short.sum())
        return weights

    def generate_weights(self, prices: pd.DataFrame) -> pd.DataFrame:
        n_bars, n_assets = prices.shape
        if n_assets < 2 * self.top_k:
            raise ValueError(
                f"Universe has {n_assets} assets, need at least {2 * self.top_k} "
                f"for top_k={self.top_k} long/short selection"
            )
        if 2 * (self.top_k + self.rank_buffer) > n_assets:
            raise ValueError(
                f"2 * (top_k + rank_buffer) = {2 * (self.top_k + self.rank_buffer)} "
                f"exceeds universe size {n_assets}"
            )

        past_end = prices.shift(self.skip_days) if self.skip_days > 0 else prices
        past_start = prices.shift(self.lookback_days)
        signal = (past_end / past_start) - 1.0

        asset_returns = prices.pct_change().fillna(0.0)
        ret_arr = asset_returns.to_numpy(dtype=float)

        rolling_vols: np.ndarray | None = None
        if self.vol_lookback is not None:
            # Exclude artificial row-0 zero return from volatility window by shifting min index
            valid_returns = prices.pct_change()
            rolling_vols = (
                valid_returns.rolling(self.vol_lookback, min_periods=self.vol_lookback)
                .std(ddof=1)
                .to_numpy(dtype=float)
            )

        weights_arr = np.zeros((n_bars, n_assets), dtype=float)
        target_w = np.zeros(n_assets, dtype=float)
        prev_longs: set[int] = set()
        prev_shorts: set[int] = set()
        first_active_idx: int | None = None

        sim_equity = 1.0
        peak_equity = 1.0
        breaker_active = False
        cost_rate = self.estimated_cost_bps / 10_000.0

        for idx in range(n_bars):
            # Update causal simulated equity and drawdown circuit-breaker from prior executed bar
            if idx >= 1 and self.max_drawdown_limit is not None:
                prev_exec = weights_arr[idx - 1]
                prev_prev_exec = weights_arr[idx - 2] if idx >= 2 else np.zeros(n_assets)
                turnover_idx = float(np.abs(prev_exec - prev_prev_exec).sum())
                net_ret_idx = float(np.dot(prev_exec, ret_arr[idx])) - turnover_idx * cost_rate
                sim_equity *= 1.0 + net_ret_idx
                peak_equity = max(peak_equity, sim_equity)
                current_dd = sim_equity / peak_equity - 1.0

                if not breaker_active and current_dd <= self.max_drawdown_limit:
                    breaker_active = True
                elif (
                    breaker_active
                    and self.drawdown_recovery is not None
                    and current_dd >= self.drawdown_recovery
                ):
                    breaker_active = False

            row = signal.iloc[idx].to_numpy(dtype=float)
            vol_row = rolling_vols[idx] if rolling_vols is not None else None
            warmup_ready = (
                not np.isnan(row).any()
                and (vol_row is None or not np.isnan(vol_row).any())
                and (self.target_vol is None or idx >= self.vol_scale_lookback)
            )

            if not warmup_ready:
                continue

            if first_active_idx is None:
                first_active_idx = idx

            is_rebalance_bar = (idx - first_active_idx) % self.rebalance_every == 0
            if is_rebalance_bar:
                longs, shorts = self._select_legs(row, prev_longs, prev_shorts)
                base_w = self._compute_base_weights(n_assets, longs, shorts, vol_row)

                if self.target_vol is not None:
                    win_start = idx - self.vol_scale_lookback + 1
                    port_hist = ret_arr[win_start : idx + 1] @ base_w
                    port_std = float(np.std(port_hist, ddof=1))
                    ann_port_vol = port_std * np.sqrt(TRADING_DAYS_PER_YEAR)
                    vol_scalar = (
                        min(self.max_leverage, self.target_vol / ann_port_vol)
                        if ann_port_vol > 1e-8
                        else 1.0
                    )
                    target_w = base_w * vol_scalar
                else:
                    target_w = base_w

                prev_longs, prev_shorts = longs, shorts

            scale = self.drawdown_scale if breaker_active else 1.0
            weights_arr[idx] = target_w * scale

        return pd.DataFrame(weights_arr, index=prices.index, columns=prices.columns)
