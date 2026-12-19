"""Reusable causal portfolio risk controls (drawdown circuit-breaker & volatility targeting)."""

from __future__ import annotations

import numpy as np

from quantforge.risk.metrics import TRADING_DAYS_PER_YEAR


def validate_drawdown_params(
    max_drawdown_limit: float | None,
    drawdown_scale: float,
    drawdown_recovery: float | None,
    estimated_cost_bps: float,
) -> float | None:
    """Validate drawdown circuit-breaker parameters and return resolved recovery threshold."""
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

    if drawdown_recovery is not None:
        return drawdown_recovery
    return 0.5 * max_drawdown_limit if max_drawdown_limit is not None else None


def compute_vol_target_scalar(
    port_hist: np.ndarray,
    target_vol: float,
    max_leverage: float,
    periods_per_year: int = TRADING_DAYS_PER_YEAR,
) -> float:
    """Return causal leverage multiplier scaling realized portfolio vol toward `target_vol`."""
    if len(port_hist) < 2:
        return 1.0
    port_std = float(np.std(port_hist, ddof=1))
    ann_port_vol = port_std * float(np.sqrt(periods_per_year))
    if ann_port_vol <= 1e-8:
        return 1.0
    return min(max_leverage, target_vol / ann_port_vol)


class CausalDrawdownBreaker:
    """Stateful causal drawdown circuit-breaker with hysteresis recovery."""

    def __init__(
        self,
        max_drawdown_limit: float | None = None,
        drawdown_scale: float = 0.5,
        drawdown_recovery: float | None = None,
        estimated_cost_bps: float = 7.0,
    ) -> None:
        resolved_recovery = validate_drawdown_params(
            max_drawdown_limit=max_drawdown_limit,
            drawdown_scale=drawdown_scale,
            drawdown_recovery=drawdown_recovery,
            estimated_cost_bps=estimated_cost_bps,
        )
        self.max_drawdown_limit = max_drawdown_limit
        self.drawdown_scale = drawdown_scale
        self.drawdown_recovery = resolved_recovery
        self.cost_rate = estimated_cost_bps / 10_000.0
        self.sim_equity = 1.0
        self.peak_equity = 1.0
        self.breaker_active = False

    @property
    def current_scale(self) -> float:
        """Current gross exposure multiplier (1.0 when inactive, `drawdown_scale` when tripped)."""
        return self.drawdown_scale if self.breaker_active else 1.0

    def update_step(self, weights_arr: np.ndarray, ret_arr: np.ndarray, idx: int) -> float:
        """Advance causal equity from bar `idx - 1 -> idx` and return exposure scale."""
        if idx < 1 or self.max_drawdown_limit is None:
            return 1.0

        prev_exec = weights_arr[idx - 1]
        prev_prev_exec = weights_arr[idx - 2] if idx >= 2 else np.zeros_like(prev_exec)
        turnover_idx = float(np.abs(prev_exec - prev_prev_exec).sum())
        net_ret_idx = float(np.dot(prev_exec, ret_arr[idx])) - turnover_idx * self.cost_rate
        self.sim_equity *= 1.0 + net_ret_idx
        self.peak_equity = max(self.peak_equity, self.sim_equity)
        current_dd = self.sim_equity / self.peak_equity - 1.0

        if not self.breaker_active and current_dd <= self.max_drawdown_limit:
            self.breaker_active = True
        elif (
            self.breaker_active
            and self.drawdown_recovery is not None
            and current_dd >= self.drawdown_recovery
        ):
            self.breaker_active = False

        return self.current_scale
