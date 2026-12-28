"""Week 03 Strategy: Time-Series Momentum (Volatility-Targeted Trend Following)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from quantforge.risk.controls import (
    CausalDrawdownBreaker,
    compute_vol_target_scalar,
    validate_drawdown_params,
)
from quantforge.risk.metrics import TRADING_DAYS_PER_YEAR
from quantforge.strategies.base import Strategy


class TimeSeriesMomentum(Strategy):
    """Volatility-targeted time-series momentum (Moskowitz-Ooi-Pedersen style).

    Evaluates each asset's own historical trend independently (unlike Week 01
    cross-sectional ranking), allowing dynamic net long exposure in bull markets
    and net short exposure in bear regimes.

    Supports both the classic single-horizon daily sign-weighted baseline and
    institutional refinements:
    - Multi-horizon trend ensemble (`lookback_days` sequence + `horizon_weights`)
      to stabilize directional signals across fast and slow trend cycles.
    - Volatility-normalized continuous trend strength (`continuous_signal=True` with
      `signal_scale`) or discrete sign with hysteresis deadband (`entry_threshold`,
      `exit_threshold`) to suppress whipsaws in choppy markets.
    - Inverse realized/EWMA volatility asset sizing (`vol_lookback`, `vol_ewma`,
      `asset_vol_target`, `max_asset_weight`) so low- and high-vol assets contribute
      balanced risk.
    - Periodic rebalancing (`rebalance_every`) and trade-threshold buffering
      (`min_weight_change`) to curb turnover and transaction-cost drag.
    - Causal portfolio volatility targeting (`target_vol`, `vol_scale_lookback`,
      `max_leverage`) and causal drawdown circuit-breaker (`max_drawdown_limit`,
      `drawdown_scale`, `drawdown_recovery`).
    """

    name = "week03_time_series_momentum"

    def __init__(
        self,
        lookback_days: int | Sequence[int] = 126,
        horizon_weights: Sequence[float] | None = None,
        skip_days: int = 0,
        vol_lookback: int = 60,
        vol_ewma: bool = False,
        asset_vol_target: float = 0.15,
        min_asset_vol: float = 0.05,
        continuous_signal: bool = False,
        signal_scale: float = 1.5,
        entry_threshold: float = 0.0,
        exit_threshold: float | None = None,
        rebalance_every: int = 1,
        min_weight_change: float = 0.0,
        allow_short: bool = True,
        max_asset_weight: float | None = None,
        target_vol: float | None = None,
        vol_scale_lookback: int = 21,
        max_leverage: float = 1.5,
        max_drawdown_limit: float | None = None,
        drawdown_scale: float = 0.50,
        drawdown_recovery: float | None = None,
        estimated_cost_bps: float = 7.0,
        name: str | None = None,
    ) -> None:
        if isinstance(lookback_days, int):
            lookbacks = [int(lookback_days)]
        else:
            lookbacks = [int(lb) for lb in lookback_days]

        if not lookbacks:
            raise ValueError("lookback_days must contain at least one horizon")
        if skip_days < 0:
            raise ValueError("skip_days must be non-negative")
        if any(lb <= skip_days for lb in lookbacks):
            raise ValueError("every lookback_days horizon must be strictly greater than skip_days")
        if len(set(lookbacks)) != len(lookbacks):
            raise ValueError("lookback_days horizons must be unique")

        if horizon_weights is None:
            h_weights = [1.0 / len(lookbacks)] * len(lookbacks)
        else:
            if len(horizon_weights) != len(lookbacks):
                raise ValueError("horizon_weights length must match lookback_days length")
            h_weights = [float(w) for w in horizon_weights]
            if any(w < 0.0 for w in h_weights) or sum(h_weights) <= 0.0:
                raise ValueError("horizon_weights must be non-negative with a positive sum")
            total_hw = sum(h_weights)
            h_weights = [w / total_hw for w in h_weights]

        if vol_lookback < 2:
            raise ValueError("vol_lookback must be at least 2")
        if asset_vol_target <= 0.0:
            raise ValueError("asset_vol_target must be strictly positive")
        if min_asset_vol <= 0.0:
            raise ValueError("min_asset_vol must be strictly positive")
        if signal_scale <= 0.0:
            raise ValueError("signal_scale must be strictly positive")
        if entry_threshold < 0.0:
            raise ValueError("entry_threshold must be non-negative")

        resolved_exit = 0.5 * entry_threshold if exit_threshold is None else float(exit_threshold)
        if not (0.0 <= resolved_exit <= entry_threshold):
            raise ValueError("exit_threshold must be in [0.0, entry_threshold]")

        if rebalance_every < 1:
            raise ValueError("rebalance_every must be at least 1")
        if min_weight_change < 0.0:
            raise ValueError("min_weight_change must be non-negative")
        if max_asset_weight is not None and max_asset_weight <= 0.0:
            raise ValueError("max_asset_weight must be strictly positive when provided")
        if target_vol is not None and target_vol <= 0.0:
            raise ValueError("target_vol must be strictly positive when provided")
        if vol_scale_lookback < 2:
            raise ValueError("vol_scale_lookback must be at least 2")
        if max_leverage <= 0.0:
            raise ValueError("max_leverage must be strictly positive")

        resolved_recovery = validate_drawdown_params(
            max_drawdown_limit=max_drawdown_limit,
            drawdown_scale=drawdown_scale,
            drawdown_recovery=drawdown_recovery,
            estimated_cost_bps=estimated_cost_bps,
        )

        self.lookbacks = tuple(lookbacks)
        self.horizon_weights = tuple(h_weights)
        self.skip_days = skip_days
        self.vol_lookback = vol_lookback
        self.vol_ewma = vol_ewma
        self.asset_vol_target = asset_vol_target
        self.min_asset_vol = min_asset_vol
        self.continuous_signal = continuous_signal
        self.signal_scale = signal_scale
        self.entry_threshold = float(entry_threshold)
        self.exit_threshold = resolved_exit
        self.rebalance_every = rebalance_every
        self.min_weight_change = min_weight_change
        self.allow_short = allow_short
        self.max_asset_weight = max_asset_weight
        self.target_vol = target_vol
        self.vol_scale_lookback = vol_scale_lookback
        self.max_leverage = max_leverage
        self.max_drawdown_limit = max_drawdown_limit
        self.drawdown_scale = drawdown_scale
        self.drawdown_recovery = resolved_recovery
        self.estimated_cost_bps = estimated_cost_bps
        if name is not None:
            self.name = name

    def _compute_ann_vols(self, prices: pd.DataFrame) -> np.ndarray:
        valid_returns = prices.pct_change()
        if self.vol_ewma:
            daily_vol = valid_returns.ewm(
                span=self.vol_lookback,
                min_periods=self.vol_lookback,
            ).std()
        else:
            daily_vol = valid_returns.rolling(
                self.vol_lookback,
                min_periods=self.vol_lookback,
            ).std(ddof=1)
        return (daily_vol * np.sqrt(TRADING_DAYS_PER_YEAR)).to_numpy(dtype=float)

    def _compute_trend_scores(
        self,
        prices: pd.DataFrame,
        ann_vols: np.ndarray,
    ) -> np.ndarray:
        n_bars, n_assets = prices.shape
        past_end = prices.shift(self.skip_days) if self.skip_days > 0 else prices
        safe_vols = np.clip(ann_vols, self.min_asset_vol, None)

        combined = np.zeros((n_bars, n_assets), dtype=float)
        any_nan = np.isnan(ann_vols)

        for lb, hw in zip(self.lookbacks, self.horizon_weights, strict=True):
            past_start = prices.shift(lb)
            cum_ret = ((past_end / past_start) - 1.0).to_numpy(dtype=float)
            any_nan = any_nan | np.isnan(cum_ret)

            horizon_years = (lb - self.skip_days) / float(TRADING_DAYS_PER_YEAR)
            horizon_vol = safe_vols * np.sqrt(horizon_years)
            z_score = np.where(np.isnan(cum_ret), np.nan, cum_ret / horizon_vol)

            if self.continuous_signal:
                comp = np.tanh(z_score / self.signal_scale)
            else:
                comp = np.where(self.entry_threshold > 0.0, z_score, np.sign(cum_ret))
            combined += hw * np.nan_to_num(comp, nan=0.0)

        combined[any_nan] = np.nan
        return combined

    def _apply_hysteresis(
        self,
        score_row: np.ndarray,
        prev_dirs: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Apply optional entry/exit deadband hysteresis per asset."""
        if self.entry_threshold <= 0.0:
            if self.continuous_signal:
                signals = score_row.copy()
                dirs = np.sign(signals)
            else:
                dirs = np.sign(score_row)
                signals = dirs.copy()
            if not self.allow_short:
                signals = np.clip(signals, 0.0, None)
                dirs = np.clip(dirs, 0.0, None)
            return signals, dirs

        n_assets = len(score_row)
        dirs = prev_dirs.copy()
        signals = np.zeros(n_assets, dtype=float)

        for i in range(n_assets):
            sc = float(score_row[i])
            d = float(dirs[i])
            if d > 0.0:
                if sc <= -self.entry_threshold:
                    d = -1.0 if self.allow_short else 0.0
                elif sc < self.exit_threshold:
                    d = 0.0
            elif d < 0.0:
                if sc >= self.entry_threshold:
                    d = 1.0
                elif sc > -self.exit_threshold:
                    d = 0.0
            else:
                if sc >= self.entry_threshold:
                    d = 1.0
                elif sc <= -self.entry_threshold and self.allow_short:
                    d = -1.0

            dirs[i] = d
            if d != 0.0:
                signals[i] = float(sc) if self.continuous_signal else d

        if not self.allow_short:
            signals = np.clip(signals, 0.0, None)
            dirs = np.clip(dirs, 0.0, None)
        return signals, dirs

    def generate_weights(self, prices: pd.DataFrame) -> pd.DataFrame:
        n_bars, n_assets = prices.shape
        if n_assets < 1:
            raise ValueError("prices DataFrame must have at least 1 asset")

        ann_vols = self._compute_ann_vols(prices)
        scores = self._compute_trend_scores(prices, ann_vols)
        ret_arr = prices.pct_change().fillna(0.0).to_numpy(dtype=float)

        weights_arr = np.zeros((n_bars, n_assets), dtype=float)
        target_w = np.zeros(n_assets, dtype=float)
        prev_dirs = np.zeros(n_assets, dtype=float)
        first_active_idx: int | None = None

        breaker = CausalDrawdownBreaker(
            max_drawdown_limit=self.max_drawdown_limit,
            drawdown_scale=self.drawdown_scale,
            drawdown_recovery=self.drawdown_recovery,
            estimated_cost_bps=self.estimated_cost_bps,
        )

        for idx in range(n_bars):
            dd_scale = breaker.update_step(weights_arr, ret_arr, idx)

            score_row = scores[idx]
            vol_row = ann_vols[idx]
            warmup_ready = (
                not np.isnan(score_row).any()
                and not np.isnan(vol_row).any()
                and (self.target_vol is None or idx >= self.vol_scale_lookback)
            )
            if not warmup_ready:
                continue

            if first_active_idx is None:
                first_active_idx = idx

            is_rebalance_bar = (idx - first_active_idx) % self.rebalance_every == 0
            if is_rebalance_bar:
                signals, prev_dirs = self._apply_hysteresis(score_row, prev_dirs)
                safe_vol = np.clip(vol_row, self.min_asset_vol, None)
                raw_w = (signals / n_assets) * (self.asset_vol_target / safe_vol)

                if self.max_asset_weight is not None:
                    raw_w = np.clip(raw_w, -self.max_asset_weight, self.max_asset_weight)

                if self.target_vol is not None:
                    win_start = idx - self.vol_scale_lookback + 1
                    port_hist = ret_arr[win_start : idx + 1] @ raw_w
                    vol_scalar = compute_vol_target_scalar(
                        port_hist, self.target_vol, self.max_leverage
                    )
                    cand_w = raw_w * vol_scalar
                else:
                    cand_w = raw_w

                gross = float(np.abs(cand_w).sum())
                if gross > self.max_leverage:
                    cand_w = cand_w * (self.max_leverage / gross)

                if self.min_weight_change > 0.0:
                    delta = np.abs(cand_w - target_w)
                    # Always execute full entries/exits; suppress small sizing drift
                    changed = (
                        (delta >= self.min_weight_change) | (cand_w == 0.0) | (target_w == 0.0)
                    )
                    target_w = np.where(changed, cand_w, target_w)
                    post_gross = float(np.abs(target_w).sum())
                    if post_gross > self.max_leverage:
                        target_w = target_w * (self.max_leverage / post_gross)
                else:
                    target_w = cand_w

            weights_arr[idx] = target_w * dd_scale

        return pd.DataFrame(weights_arr, index=prices.index, columns=prices.columns)
