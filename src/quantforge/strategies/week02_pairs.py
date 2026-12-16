"""Week 02 Strategy: Statistical Arbitrage — Cointegrated Pairs Trading."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from quantforge.risk.metrics import TRADING_DAYS_PER_YEAR
from quantforge.strategies.base import Strategy

# Calibrated Engle-Granger (N=2, constant, no trend) ADF quantile surface:
# crit(p, T) = c_inf + c_1 / T + c_2 / T^2 (MacKinnon 2010 for 1%/5%/10%,
# finite-sample calibrated across remaining quantiles).
_EG_PROBS = np.array(
    [0.001, 0.005, 0.01, 0.025, 0.05, 0.10, 0.15, 0.25, 0.50, 0.75, 0.90, 0.99],
    dtype=float,
)
_EG_C_INF = np.array(
    [-4.50, -4.16, -3.9001, -3.59, -3.3377, -3.0462, -2.84, -2.56, -2.05, -1.53, -1.02, 0.04],
    dtype=float,
)
_EG_C_1 = np.array(
    [-18.0, -12.0, -10.534, -7.2, -5.967, -4.069, -3.0, -1.5, 0.0, 1.0, 2.0, 3.0],
    dtype=float,
)
_EG_C_2 = np.array(
    [0.0, 0.0, -30.03, 0.0, -8.98, -5.73, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    dtype=float,
)


@dataclass(frozen=True)
class EngleGrangerResult:
    """Output of a two-step Engle-Granger cointegration test on log prices."""

    asset_y: str
    asset_x: str
    alpha: float
    beta: float
    adf_stat: float
    p_value: float
    half_life: float
    spread_std: float


@dataclass
class _TrackedPair:
    """Mutable trading state for one cointegrated pair slot."""

    idx_y: int
    idx_x: int
    alpha: float
    beta: float
    p_value: float
    half_life: float
    pos: int = 0
    days_held: int = 0
    cooldown: bool = False
    active_selection: bool = True
    entry_alloc: float = 0.0

    @property
    def canonical_key(self) -> tuple[int, int]:
        return (min(self.idx_y, self.idx_x), max(self.idx_y, self.idx_x))


def mackinnon_eg_pvalue(adf_stat: float, n_obs: int) -> float:
    """Approximate Engle-Granger (N=2, constant) finite-sample p-value."""
    if not np.isfinite(adf_stat):
        return 1.0
    t_eff = max(int(n_obs), 25)
    crit = _EG_C_INF + _EG_C_1 / t_eff + _EG_C_2 / (t_eff**2)

    if adf_stat <= crit[0]:
        # Smooth exponential tail below p=0.001
        excess = crit[0] - adf_stat
        return float(max(1e-6, 0.001 * np.exp(-1.5 * excess)))
    if adf_stat >= crit[-1]:
        return 0.999
    return float(np.interp(adf_stat, crit, _EG_PROBS))


def estimate_half_life(spread: np.ndarray) -> float:
    """Estimate Ornstein-Uhlenbeck mean-reversion half-life (days) via AR(1) fit."""
    if len(spread) < 5:
        return float("inf")
    s_lag = spread[:-1]
    s_curr = spread[1:]
    s_lag_centered = s_lag - float(np.mean(s_lag))
    denom = float(np.dot(s_lag_centered, s_lag_centered))
    if denom <= 1e-14:
        return float("inf")
    s_curr_centered = s_curr - float(np.mean(s_curr))
    phi = float(np.dot(s_lag_centered, s_curr_centered) / denom)
    if not (0.0 < phi < 1.0):
        return float("inf")
    return float(-np.log(2.0) / np.log(phi))


def _adf_t_stat(residuals: np.ndarray, max_lags: int = 1) -> tuple[float, int]:
    """Compute zero-intercept Augmented Dickey-Fuller t-statistic on OLS residuals."""
    n = len(residuals)
    lags = max(0, min(max_lags, (n - 5) // 3))
    du = np.diff(residuals)
    if len(du) <= lags + 2:
        return 0.0, max(n, 25)

    n_rows = len(du) - lags
    y_dep = du[lags:]
    u_lag = residuals[lags : lags + n_rows]

    if lags == 0:
        denom = float(np.dot(u_lag, u_lag))
        if denom <= 1e-14:
            return 0.0, n_rows
        gamma = float(np.dot(u_lag, y_dep) / denom)
        err = y_dep - gamma * u_lag
        s2 = float(np.dot(err, err)) / max(1, n_rows - 1)
        se = float(np.sqrt(max(s2 / denom, 1e-18)))
        return gamma / se, n_rows

    design = np.empty((n_rows, 1 + lags), dtype=float)
    design[:, 0] = u_lag
    for lag in range(1, lags + 1):
        design[:, lag] = du[lags - lag : lags - lag + n_rows]

    xtx = design.T @ design
    xtx.flat[:: xtx.shape[0] + 1] += 1e-12
    try:
        coef = np.linalg.solve(xtx, design.T @ y_dep)
        inv_xtx = np.linalg.inv(xtx)
    except np.linalg.LinAlgError:
        return 0.0, n_rows

    err = y_dep - design @ coef
    dof = max(1, n_rows - (1 + lags))
    s2 = float(np.dot(err, err)) / dof
    var_gamma = max(s2 * float(inv_xtx[0, 0]), 1e-18)
    return float(coef[0] / np.sqrt(var_gamma)), n_rows


def engle_granger_test(
    y: np.ndarray,
    x: np.ndarray,
    max_lags: int = 1,
    asset_y: str = "Y",
    asset_x: str = "X",
) -> EngleGrangerResult:
    """Run two-step Engle-Granger cointegration test between two log-price series."""
    y_arr = np.asarray(y, dtype=float)
    x_arr = np.asarray(x, dtype=float)
    if y_arr.ndim != 1 or x_arr.ndim != 1 or len(y_arr) != len(x_arr):
        raise ValueError("y and x must be 1D arrays of equal length")
    if len(y_arr) < 15:
        raise ValueError("Need at least 15 observations for Engle-Granger test")

    xm = float(np.mean(x_arr))
    ym = float(np.mean(y_arr))
    dx = x_arr - xm
    dy = y_arr - ym
    var_x = float(np.dot(dx, dx))
    if var_x <= 1e-14:
        return EngleGrangerResult(
            asset_y=asset_y,
            asset_x=asset_x,
            alpha=ym,
            beta=0.0,
            adf_stat=0.0,
            p_value=1.0,
            half_life=float("inf"),
            spread_std=0.0,
        )

    beta = float(np.dot(dx, dy) / var_x)
    alpha = ym - beta * xm
    residuals = y_arr - (alpha + beta * x_arr)
    spread_std = float(np.std(residuals, ddof=1))
    if spread_std <= 1e-10:
        return EngleGrangerResult(
            asset_y=asset_y,
            asset_x=asset_x,
            alpha=alpha,
            beta=beta,
            adf_stat=0.0,
            p_value=1.0,
            half_life=float("inf"),
            spread_std=spread_std,
        )

    adf_stat, n_eff = _adf_t_stat(residuals, max_lags=max_lags)
    p_value = mackinnon_eg_pvalue(adf_stat, n_eff)
    half_life = estimate_half_life(residuals)

    return EngleGrangerResult(
        asset_y=asset_y,
        asset_x=asset_x,
        alpha=alpha,
        beta=beta,
        adf_stat=adf_stat,
        p_value=p_value,
        half_life=half_life,
        spread_std=spread_std,
    )


def select_cointegrated_pairs(
    log_prices: pd.DataFrame,
    p_value_threshold: float = 0.05,
    adf_lags: int = 1,
    min_hedge_ratio: float = 0.25,
    max_hedge_ratio: float = 4.0,
    min_half_life: float = 1.0,
    max_half_life: float | None = None,
    max_pairs: int | None = 5,
    allow_overlapping_assets: bool = True,
) -> list[EngleGrangerResult]:
    """Screen all asset pairs via Engle-Granger and return top passing cointegrated pairs."""
    cols = list(log_prices.columns)
    arr = log_prices.to_numpy(dtype=float)
    n_obs, n_assets = arr.shape
    if n_obs < 15 or n_assets < 2:
        return []

    means = np.mean(arr, axis=0)
    centered = arr - means
    cov_mat = centered.T @ centered
    var_vec = np.diag(cov_mat)

    valid_x = var_vec > 1e-14
    safe_var = np.where(valid_x[None, :], var_vec[None, :], 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        beta_mat = np.where(valid_x[None, :], cov_mat / safe_var, 0.0)

    mask = (beta_mat >= min_hedge_ratio) & (beta_mat <= max_hedge_ratio)
    np.fill_diagonal(mask, False)
    iy_arr, ix_arr = np.where(mask)
    if len(iy_arr) == 0:
        return []

    betas = beta_mat[iy_arr, ix_arr]
    alphas = means[iy_arr] - betas * means[ix_arr]
    residuals = arr[:, iy_arr].T - (alphas[:, None] + betas[:, None] * arr[:, ix_arr].T)
    spread_stds = np.std(residuals, axis=1, ddof=1)

    non_const = spread_stds > 1e-10
    if not np.any(non_const):
        return []
    iy_arr = iy_arr[non_const]
    ix_arr = ix_arr[non_const]
    betas = betas[non_const]
    alphas = alphas[non_const]
    residuals = residuals[non_const]
    spread_stds = spread_stds[non_const]

    lags = max(0, min(adf_lags, (n_obs - 5) // 3))
    if lags == 0 and n_obs > 3:
        du = np.diff(residuals, axis=1)
        u_lag = residuals[:, :-1]
        n_eff = n_obs - 1
        denom = np.sum(u_lag * u_lag, axis=1)
        safe_denom = np.maximum(denom, 1e-18)
        gamma = np.sum(u_lag * du, axis=1) / safe_denom
        err = du - gamma[:, None] * u_lag
        s2 = np.sum(err * err, axis=1) / max(1, n_eff - 1)
        se = np.sqrt(np.maximum(s2 / safe_denom, 1e-18))
        adf_stats = np.where(denom > 1e-14, gamma / se, 0.0)
        n_effs = np.full(len(iy_arr), n_eff, dtype=int)
    else:
        adf_stats = np.empty(len(iy_arr), dtype=float)
        n_effs = np.empty(len(iy_arr), dtype=int)
        for m in range(len(iy_arr)):
            adf_stats[m], n_effs[m] = _adf_t_stat(residuals[m], max_lags=adf_lags)

    best_by_pair: dict[tuple[int, int], EngleGrangerResult] = {}
    for m in range(len(iy_arr)):
        p_val = mackinnon_eg_pvalue(float(adf_stats[m]), int(n_effs[m]))
        if p_val > p_value_threshold:
            continue
        hl = estimate_half_life(residuals[m])
        if hl < min_half_life:
            continue
        if max_half_life is not None and hl > max_half_life:
            continue

        iy = int(iy_arr[m])
        ix = int(ix_arr[m])
        res = EngleGrangerResult(
            asset_y=cols[iy],
            asset_x=cols[ix],
            alpha=float(alphas[m]),
            beta=float(betas[m]),
            adf_stat=float(adf_stats[m]),
            p_value=p_val,
            half_life=hl,
            spread_std=float(spread_stds[m]),
        )
        key = (min(iy, ix), max(iy, ix))
        prev = best_by_pair.get(key)
        if prev is None or (res.p_value, res.adf_stat) < (prev.p_value, prev.adf_stat):
            best_by_pair[key] = res

    candidates = sorted(best_by_pair.values(), key=lambda r: (r.p_value, r.adf_stat))
    if allow_overlapping_assets:
        return candidates[:max_pairs] if max_pairs is not None else candidates

    selected: list[EngleGrangerResult] = []
    used_assets: set[str] = set()
    for cand in candidates:
        if cand.asset_y in used_assets or cand.asset_x in used_assets:
            continue
        selected.append(cand)
        used_assets.add(cand.asset_y)
        used_assets.add(cand.asset_x)
        if max_pairs is not None and len(selected) >= max_pairs:
            break
    return selected


class CointegratedPairsTrading(Strategy):
    """Engle-Granger cointegration pairs trading with z-score entry/exit hysteresis.

    Supports both the classical baseline and institutional stat-arb refinements:
    - Periodic causal pair formation using Engle-Granger two-step cointegration
      on log prices (`formation_window`, `formation_interval`, `p_value_threshold`).
    - Ornstein-Uhlenbeck half-life filtering (`min_half_life`, `max_half_life`)
      and disjoint asset selection (`allow_overlapping_assets`) to prevent
      slow-reverting spreads and single-stock concentration.
    - Spread z-score entry/exit hysteresis, divergence stop-loss with cooldown
      (`stop_z`), and time-stop (`max_holding_days`).
    - Inverse-spread-volatility pair allocation, causal portfolio volatility
      targeting (`target_vol`), and a causal drawdown circuit-breaker.
    - Independent per-pair volatility budgeting (`independent_pair_sizing`) that
      freezes each trade's spread-risk notional at entry to eliminate
      cross-pair resize churn.
    """

    name = "week02_cointegrated_pairs"

    def __init__(
        self,
        formation_window: int = 126,
        formation_interval: int = 21,
        zscore_window: int = 21,
        p_value_threshold: float = 0.05,
        adf_lags: int = 1,
        entry_z: float = 2.0,
        exit_z: float = 0.5,
        stop_z: float | None = None,
        max_pairs: int = 5,
        min_hedge_ratio: float = 0.25,
        max_hedge_ratio: float = 4.0,
        min_half_life: float = 1.0,
        max_half_life: float | None = None,
        allow_overlapping_assets: bool = True,
        max_holding_days: int | None = None,
        hedge_weighted: bool = True,
        inverse_vol_sizing: bool = False,
        independent_pair_sizing: bool = False,
        max_pair_leverage: float = 0.45,
        target_vol: float | None = None,
        vol_scale_lookback: int = 21,
        max_leverage: float = 1.5,
        max_drawdown_limit: float | None = None,
        drawdown_scale: float = 0.50,
        drawdown_recovery: float | None = None,
        estimated_cost_bps: float = 7.0,
        name: str | None = None,
    ) -> None:
        if formation_window < 30:
            raise ValueError("formation_window must be at least 30")
        if formation_interval < 1:
            raise ValueError("formation_interval must be at least 1")
        if zscore_window < 5 or zscore_window > formation_window:
            raise ValueError("zscore_window must be in [5, formation_window]")
        if not (0.0 < p_value_threshold <= 1.0):
            raise ValueError("p_value_threshold must be in (0.0, 1.0]")
        if adf_lags < 0:
            raise ValueError("adf_lags must be non-negative")
        if entry_z <= 0.0:
            raise ValueError("entry_z must be strictly positive")
        if exit_z < 0.0 or exit_z >= entry_z:
            raise ValueError("exit_z must be in [0.0, entry_z)")
        if stop_z is not None and stop_z <= entry_z:
            raise ValueError("stop_z must be strictly greater than entry_z when provided")
        if max_pairs < 1:
            raise ValueError("max_pairs must be at least 1")
        if min_hedge_ratio <= 0.0 or max_hedge_ratio < min_hedge_ratio:
            raise ValueError(
                "hedge ratio bounds must satisfy 0 < min_hedge_ratio <= max_hedge_ratio"
            )
        if min_half_life < 0.0:
            raise ValueError("min_half_life must be non-negative")
        if max_half_life is not None and max_half_life <= min_half_life:
            raise ValueError("max_half_life must be strictly greater than min_half_life")
        if max_holding_days is not None and max_holding_days < 1:
            raise ValueError("max_holding_days must be at least 1 when provided")
        if target_vol is not None and target_vol <= 0.0:
            raise ValueError("target_vol must be strictly positive when provided")
        if vol_scale_lookback < 2:
            raise ValueError("vol_scale_lookback must be at least 2")
        if max_leverage <= 0.0:
            raise ValueError("max_leverage must be strictly positive")
        if max_pair_leverage <= 0.0:
            raise ValueError("max_pair_leverage must be strictly positive")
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

        self.formation_window = formation_window
        self.formation_interval = formation_interval
        self.zscore_window = zscore_window
        self.p_value_threshold = p_value_threshold
        self.adf_lags = adf_lags
        self.entry_z = entry_z
        self.exit_z = exit_z
        self.stop_z = stop_z
        self.max_pairs = max_pairs
        self.min_hedge_ratio = min_hedge_ratio
        self.max_hedge_ratio = max_hedge_ratio
        self.min_half_life = min_half_life
        self.max_half_life = max_half_life
        self.allow_overlapping_assets = allow_overlapping_assets
        self.max_holding_days = max_holding_days
        self.hedge_weighted = hedge_weighted
        self.inverse_vol_sizing = inverse_vol_sizing
        self.independent_pair_sizing = independent_pair_sizing
        self.max_pair_leverage = max_pair_leverage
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

    def _pair_unit_weights(self, beta: float) -> tuple[float, float]:
        if self.hedge_weighted:
            denom = 1.0 + abs(beta)
            return 1.0 / denom, -abs(beta) / denom
        return 0.5, -0.5

    def _refresh_tracked_pairs(
        self,
        log_window: pd.DataFrame,
        col_to_idx: dict[str, int],
        tracked: list[_TrackedPair],
    ) -> list[_TrackedPair]:
        selected = select_cointegrated_pairs(
            log_window,
            p_value_threshold=self.p_value_threshold,
            adf_lags=self.adf_lags,
            min_hedge_ratio=self.min_hedge_ratio,
            max_hedge_ratio=self.max_hedge_ratio,
            min_half_life=self.min_half_life,
            max_half_life=self.max_half_life,
            max_pairs=None if not self.allow_overlapping_assets else self.max_pairs,
            allow_overlapping_assets=True,
        )

        selected_by_key: dict[tuple[int, int], EngleGrangerResult] = {}
        for res in selected:
            iy, ix = col_to_idx[res.asset_y], col_to_idx[res.asset_x]
            key = (min(iy, ix), max(iy, ix))
            if key not in selected_by_key:
                selected_by_key[key] = res

        # Retain open trades to finish mean-reversion/stop/time-stop; drop flat unselected slots.
        kept: list[_TrackedPair] = []
        used_keys: set[tuple[int, int]] = set()
        used_assets: set[int] = set()
        for slot in tracked:
            key = slot.canonical_key
            in_new = key in selected_by_key
            if slot.pos != 0:
                slot.active_selection = in_new
                kept.append(slot)
                used_keys.add(key)
                used_assets.add(slot.idx_y)
                used_assets.add(slot.idx_x)
            elif in_new and len(kept) < self.max_pairs:
                if not self.allow_overlapping_assets and (
                    slot.idx_y in used_assets or slot.idx_x in used_assets
                ):
                    continue
                fresh = selected_by_key[key]
                kept.append(
                    _TrackedPair(
                        idx_y=col_to_idx[fresh.asset_y],
                        idx_x=col_to_idx[fresh.asset_x],
                        alpha=fresh.alpha,
                        beta=fresh.beta,
                        p_value=fresh.p_value,
                        half_life=fresh.half_life,
                        pos=0,
                        days_held=0,
                        cooldown=slot.cooldown,
                        active_selection=True,
                    )
                )
                used_keys.add(key)
                used_assets.add(slot.idx_y)
                used_assets.add(slot.idx_x)

        for res in selected:
            if len(kept) >= self.max_pairs:
                break
            iy, ix = col_to_idx[res.asset_y], col_to_idx[res.asset_x]
            key = (min(iy, ix), max(iy, ix))
            if key in used_keys:
                continue
            if not self.allow_overlapping_assets and (iy in used_assets or ix in used_assets):
                continue
            kept.append(
                _TrackedPair(
                    idx_y=iy,
                    idx_x=ix,
                    alpha=res.alpha,
                    beta=res.beta,
                    p_value=res.p_value,
                    half_life=res.half_life,
                    pos=0,
                    days_held=0,
                    cooldown=False,
                    active_selection=True,
                )
            )
            used_keys.add(key)
            used_assets.add(iy)
            used_assets.add(ix)

        return kept

    def _compute_entry_allocation(
        self,
        slot: _TrackedPair,
        ret_arr: np.ndarray,
        idx: int,
    ) -> float:
        """Compute fixed per-trade notional budget at pair entry for independent sizing."""
        if self.target_vol is None or idx < self.vol_scale_lookback:
            return min(self.max_pair_leverage, 1.0 / float(self.max_pairs))

        pair_vol_target = self.target_vol / float(np.sqrt(self.max_pairs))
        uy, ux = self._pair_unit_weights(slot.beta)
        vol_win = max(self.vol_scale_lookback, self.zscore_window)
        v_start = max(0, idx - vol_win + 1)
        pair_hist = (
            ret_arr[v_start : idx + 1, slot.idx_y] * uy
            + ret_arr[v_start : idx + 1, slot.idx_x] * ux
        )
        p_std = float(np.std(pair_hist, ddof=1)) if len(pair_hist) > 1 else 0.0
        p_ann_vol = p_std * float(np.sqrt(TRADING_DAYS_PER_YEAR))
        return min(self.max_pair_leverage, pair_vol_target / max(p_ann_vol, 1e-3))

    def generate_weights(self, prices: pd.DataFrame) -> pd.DataFrame:
        n_bars, n_assets = prices.shape
        if n_assets < 2:
            raise ValueError("Universe must contain at least 2 assets for pairs trading")
        if (prices <= 0.0).any().any():
            raise ValueError("prices must be strictly positive for log-price cointegration")

        log_prices = np.log(prices)
        log_arr = log_prices.to_numpy(dtype=float)
        ret_arr = prices.pct_change().fillna(0.0).to_numpy(dtype=float)
        col_to_idx = {str(col): i for i, col in enumerate(prices.columns)}

        weights_arr = np.zeros((n_bars, n_assets), dtype=float)
        tracked: list[_TrackedPair] = []
        first_active_idx = self.formation_window - 1
        prev_signature: tuple[tuple[int, int, int], ...] = ()
        target_w = np.zeros(n_assets, dtype=float)

        sim_equity = 1.0
        peak_equity = 1.0
        breaker_active = False
        cost_rate = self.estimated_cost_bps / 10_000.0

        for idx in range(n_bars):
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

            if idx < first_active_idx:
                continue

            if (idx - first_active_idx) % self.formation_interval == 0:
                win_start = idx - self.formation_window + 1
                tracked = self._refresh_tracked_pairs(
                    log_prices.iloc[win_start : idx + 1], col_to_idx, tracked
                )

            z_start = idx - self.zscore_window + 1
            survivors: list[_TrackedPair] = []
            for slot in tracked:
                s_win = log_arr[z_start : idx + 1, slot.idx_y] - (
                    slot.beta * log_arr[z_start : idx + 1, slot.idx_x]
                )
                mu = float(np.mean(s_win))
                sigma = float(np.std(s_win, ddof=1))
                z = (float(s_win[-1]) - mu) / sigma if sigma > 1e-8 else 0.0

                if slot.cooldown and abs(z) <= self.exit_z:
                    slot.cooldown = False

                if slot.pos == 0:
                    if slot.active_selection and not slot.cooldown:
                        under_stop = self.stop_z is None or abs(z) < self.stop_z
                        if under_stop and z <= -self.entry_z:
                            slot.pos = 1
                            slot.days_held = 1
                        elif under_stop and z >= self.entry_z:
                            slot.pos = -1
                            slot.days_held = 1
                        if slot.pos != 0 and self.independent_pair_sizing:
                            slot.entry_alloc = self._compute_entry_allocation(slot, ret_arr, idx)
                else:
                    slot.days_held += 1
                    mean_reverted = (slot.pos == 1 and z >= -self.exit_z) or (
                        slot.pos == -1 and z <= self.exit_z
                    )
                    stopped = self.stop_z is not None and (
                        (slot.pos == 1 and z <= -self.stop_z)
                        or (slot.pos == -1 and z >= self.stop_z)
                    )
                    timed_out = (
                        self.max_holding_days is not None
                        and slot.days_held >= self.max_holding_days
                    )
                    if mean_reverted:
                        slot.pos = 0
                        slot.days_held = 0
                        slot.entry_alloc = 0.0
                    elif stopped:
                        slot.pos = 0
                        slot.days_held = 0
                        slot.entry_alloc = 0.0
                        slot.cooldown = True
                    elif timed_out:
                        slot.pos = 0
                        slot.days_held = 0
                        slot.entry_alloc = 0.0

                if slot.pos != 0 or slot.active_selection:
                    survivors.append(slot)

            tracked = survivors
            active_slots = [s for s in tracked if s.pos != 0]

            if not active_slots:
                target_w = np.zeros(n_assets, dtype=float)
                prev_signature = ()
                weights_arr[idx] = 0.0
                continue

            if self.independent_pair_sizing:
                base_w = np.zeros(n_assets, dtype=float)
                for s in active_slots:
                    uy, ux = self._pair_unit_weights(s.beta)
                    alloc = s.entry_alloc * s.pos
                    base_w[s.idx_y] += alloc * uy
                    base_w[s.idx_x] += alloc * ux
                gross = float(np.abs(base_w).sum())
                if gross > self.max_leverage:
                    base_w *= self.max_leverage / gross
                scale = self.drawdown_scale if breaker_active else 1.0
                weights_arr[idx] = base_w * scale
                continue

            cur_signature = tuple(
                sorted((s.idx_y, s.idx_x, s.pos) for s in active_slots)
            )
            recompute_target = (cur_signature != prev_signature) or (
                (idx - first_active_idx) % self.formation_interval == 0
            )
            if recompute_target:
                n_active = len(active_slots)
                gross_budget = n_active / float(self.max_pairs)
                if self.inverse_vol_sizing and idx >= self.vol_scale_lookback:
                    v_start = idx - self.vol_scale_lookback + 1
                    inv_vols = np.empty(n_active, dtype=float)
                    for k, s in enumerate(active_slots):
                        uy, ux = self._pair_unit_weights(s.beta)
                        pair_hist = (
                            ret_arr[v_start : idx + 1, s.idx_y] * uy
                            + ret_arr[v_start : idx + 1, s.idx_x] * ux
                        )
                        p_vol = float(np.std(pair_hist, ddof=1))
                        inv_vols[k] = 1.0 / max(p_vol, 1e-4)
                    pair_allocs = gross_budget * (inv_vols / float(inv_vols.sum()))
                else:
                    pair_allocs = np.full(n_active, 1.0 / float(self.max_pairs), dtype=float)

                base_w = np.zeros(n_assets, dtype=float)
                for k, s in enumerate(active_slots):
                    uy, ux = self._pair_unit_weights(s.beta)
                    alloc = float(pair_allocs[k]) * s.pos
                    base_w[s.idx_y] += alloc * uy
                    base_w[s.idx_x] += alloc * ux

                if self.target_vol is not None and idx >= self.vol_scale_lookback:
                    v_start = idx - self.vol_scale_lookback + 1
                    port_hist = ret_arr[v_start : idx + 1] @ base_w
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

                prev_signature = cur_signature

            scale = self.drawdown_scale if breaker_active else 1.0
            weights_arr[idx] = target_w * scale

        return pd.DataFrame(weights_arr, index=prices.index, columns=prices.columns)
