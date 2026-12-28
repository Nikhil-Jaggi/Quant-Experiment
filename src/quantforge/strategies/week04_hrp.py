"""Week 04 Strategy: Hierarchical Risk Parity (HRP) with Macro Volatility Regime Filter."""

from __future__ import annotations

import numpy as np
import pandas as pd

from quantforge.optimization.hrp import (
    VALID_COV_METHODS,
    VALID_LINKAGE_METHODS,
    CovMethod,
    LinkageMethod,
    cov_to_corr,
    estimate_covariance,
    hrp_allocate,
)
from quantforge.risk.controls import (
    CausalDrawdownBreaker,
    compute_vol_target_scalar,
    validate_drawdown_params,
)
from quantforge.risk.metrics import TRADING_DAYS_PER_YEAR
from quantforge.strategies.base import Strategy


class HierarchicalRiskParityStrategy(Strategy):
    """Long-only Hierarchical Risk Parity (HRP) with causal Macro Volatility Regime Filter.

    Constructs diversified risk-balanced weights via Operations Research agglomerative
    clustering and recursive bisection (`quantforge.optimization.hrp`). Supports both:
    - Classic López de Prado HRP baseline (`sample` covariance, `single` linkage,
      fully invested monthly rebalance).
    - Institutional refinements: Ledoit-Wolf shrinkage or EWMA covariance, `ward` linkage,
      asset concentration caps (`max_asset_weight`), trade buffering (`min_weight_change`),
      a causal Macro Volatility + Correlation Stress Regime Filter (`regime_filter=True`),
      causal portfolio volatility targeting (`target_vol`), and a causal drawdown
      circuit-breaker (`max_drawdown_limit`).
    """

    name = "week04_hierarchical_risk_parity"

    def __init__(
        self,
        cov_lookback: int = 126,
        cov_method: CovMethod = "sample",
        ewma_span: int | None = None,
        linkage_method: LinkageMethod = "single",
        rebalance_every: int = 21,
        max_asset_weight: float | None = None,
        min_weight_change: float = 0.0,
        regime_filter: bool = False,
        regime_short_vol_lookback: int = 21,
        regime_long_vol_lookback: int = 126,
        regime_vol_ratio_threshold: float = 1.15,
        regime_vol_ratio_span: float = 0.50,
        regime_corr_lookback: int = 42,
        regime_high_corr: float | None = 0.45,
        regime_high_vol: float | None = None,
        regime_min_exposure: float = 0.25,
        target_vol: float | None = None,
        vol_scale_lookback: int = 21,
        max_leverage: float = 1.0,
        max_drawdown_limit: float | None = None,
        drawdown_scale: float = 0.50,
        drawdown_recovery: float | None = None,
        estimated_cost_bps: float = 7.0,
        name: str | None = None,
    ) -> None:
        if cov_lookback < 10:
            raise ValueError("cov_lookback must be at least 10")
        if cov_method not in VALID_COV_METHODS:
            raise ValueError(f"cov_method must be one of {VALID_COV_METHODS}")
        if ewma_span is not None and ewma_span < 2:
            raise ValueError("ewma_span must be at least 2 when provided")
        if linkage_method not in VALID_LINKAGE_METHODS:
            raise ValueError(f"linkage_method must be one of {VALID_LINKAGE_METHODS}")
        if rebalance_every < 1:
            raise ValueError("rebalance_every must be at least 1")
        if max_asset_weight is not None and max_asset_weight <= 0.0:
            raise ValueError("max_asset_weight must be strictly positive when provided")
        if min_weight_change < 0.0:
            raise ValueError("min_weight_change must be non-negative")
        if regime_short_vol_lookback < 2:
            raise ValueError("regime_short_vol_lookback must be at least 2")
        if regime_long_vol_lookback <= regime_short_vol_lookback:
            raise ValueError(
                "regime_long_vol_lookback must be strictly greater than regime_short_vol_lookback"
            )
        if regime_vol_ratio_threshold <= 0.0:
            raise ValueError("regime_vol_ratio_threshold must be strictly positive")
        if regime_vol_ratio_span <= 0.0:
            raise ValueError("regime_vol_ratio_span must be strictly positive")
        if regime_corr_lookback < 5:
            raise ValueError("regime_corr_lookback must be at least 5")
        if regime_high_corr is not None and not (-1.0 < regime_high_corr < 1.0):
            raise ValueError("regime_high_corr must be in (-1.0, 1.0) when provided")
        if regime_high_vol is not None and regime_high_vol <= 0.0:
            raise ValueError("regime_high_vol must be strictly positive when provided")
        if not (0.0 <= regime_min_exposure <= 1.0):
            raise ValueError("regime_min_exposure must be in [0.0, 1.0]")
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

        self.cov_lookback = cov_lookback
        self.cov_method: CovMethod = cov_method
        self.ewma_span = ewma_span
        self.linkage_method: LinkageMethod = linkage_method
        self.rebalance_every = rebalance_every
        self.max_asset_weight = max_asset_weight
        self.min_weight_change = min_weight_change

        self.regime_filter = regime_filter
        self.regime_short_vol_lookback = regime_short_vol_lookback
        self.regime_long_vol_lookback = regime_long_vol_lookback
        self.regime_vol_ratio_threshold = regime_vol_ratio_threshold
        self.regime_vol_ratio_span = regime_vol_ratio_span
        self.regime_corr_lookback = regime_corr_lookback
        self.regime_high_corr = regime_high_corr
        self.regime_high_vol = regime_high_vol
        self.regime_min_exposure = regime_min_exposure

        self.target_vol = target_vol
        self.vol_scale_lookback = vol_scale_lookback
        self.max_leverage = max_leverage
        self.max_drawdown_limit = max_drawdown_limit
        self.drawdown_scale = drawdown_scale
        self.drawdown_recovery = resolved_recovery
        self.estimated_cost_bps = estimated_cost_bps
        if name is not None:
            self.name = name

    def _compute_regime_exposure(self, ret_arr: np.ndarray, idx: int) -> float:
        """Return causal macro volatility & correlation stress exposure multiplier in [min, 1.0]."""
        if not self.regime_filter:
            return 1.0

        basket_ret = np.mean(ret_arr[: idx + 1], axis=1)
        short_win = basket_ret[idx - self.regime_short_vol_lookback + 1 : idx + 1]
        long_win = basket_ret[idx - self.regime_long_vol_lookback + 1 : idx + 1]

        short_vol = float(np.std(short_win, ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR))
        long_vol = float(np.std(long_win, ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR))
        vol_ratio = short_vol / max(long_vol, 1e-8)

        vol_stress = 0.0
        if vol_ratio > self.regime_vol_ratio_threshold:
            vol_stress = (vol_ratio - self.regime_vol_ratio_threshold) / self.regime_vol_ratio_span

        abs_vol_stress = 0.0
        if self.regime_high_vol is not None and short_vol > self.regime_high_vol:
            abs_vol_stress = (short_vol - self.regime_high_vol) / max(
                1e-6, 0.5 * self.regime_high_vol
            )

        corr_stress = 0.0
        if self.regime_high_corr is not None and ret_arr.shape[1] >= 2:
            corr_win = ret_arr[idx - self.regime_corr_lookback + 1 : idx + 1]
            cov_c, _ = estimate_covariance(corr_win, method="sample")
            corr_mat = cov_to_corr(cov_c)
            n_assets = corr_mat.shape[0]
            off_diag = corr_mat[~np.eye(n_assets, dtype=bool)]
            mean_corr = float(np.mean(off_diag))
            if mean_corr > self.regime_high_corr:
                corr_stress = (mean_corr - self.regime_high_corr) / max(
                    1e-6, 0.35 * (1.0 - self.regime_high_corr)
                )

        stress = float(np.clip(max(vol_stress, abs_vol_stress, corr_stress), 0.0, 1.0))
        return 1.0 - stress * (1.0 - self.regime_min_exposure)

    def generate_weights(self, prices: pd.DataFrame) -> pd.DataFrame:
        n_bars, n_assets = prices.shape
        if n_assets < 1:
            raise ValueError("prices DataFrame must have at least 1 asset")

        eff_max_weight = self.max_asset_weight
        if eff_max_weight is not None and eff_max_weight * n_assets < 1.0 - 1e-12:
            eff_max_weight = 1.0 / n_assets

        ret_arr = prices.pct_change().fillna(0.0).to_numpy(dtype=float)
        weights_arr = np.zeros((n_bars, n_assets), dtype=float)
        base_hrp_w = np.zeros(n_assets, dtype=float)
        target_w = np.zeros(n_assets, dtype=float)
        first_active_idx: int | None = None

        warmup_bars = self.cov_lookback
        if self.regime_filter:
            warmup_bars = max(
                warmup_bars,
                self.regime_long_vol_lookback,
                self.regime_corr_lookback,
            )
        if self.target_vol is not None:
            warmup_bars = max(warmup_bars, self.vol_scale_lookback)

        breaker = CausalDrawdownBreaker(
            max_drawdown_limit=self.max_drawdown_limit,
            drawdown_scale=self.drawdown_scale,
            drawdown_recovery=self.drawdown_recovery,
            estimated_cost_bps=self.estimated_cost_bps,
        )

        for idx in range(n_bars):
            dd_scale = breaker.update_step(weights_arr, ret_arr, idx)
            if idx < warmup_bars:
                continue

            if first_active_idx is None:
                first_active_idx = idx

            is_rebalance_bar = (idx - first_active_idx) % self.rebalance_every == 0
            if is_rebalance_bar:
                cov_win = ret_arr[idx - self.cov_lookback + 1 : idx + 1]
                hrp_res = hrp_allocate(
                    cov_win,
                    cov_method=self.cov_method,
                    linkage_method=self.linkage_method,
                    ewma_span=self.ewma_span,
                    max_weight=eff_max_weight,
                )
                base_hrp_w = hrp_res.weights

                regime_scale = self._compute_regime_exposure(ret_arr, idx)
                cand_w = base_hrp_w * regime_scale

                if self.target_vol is not None:
                    v_start = idx - self.vol_scale_lookback + 1
                    port_hist = ret_arr[v_start : idx + 1] @ base_hrp_w
                    vol_scalar = compute_vol_target_scalar(
                        port_hist, self.target_vol, self.max_leverage
                    )
                    # Cap total scaling cleanly by max_leverage while honoring regime_scale
                    cand_w = base_hrp_w * min(self.max_leverage, vol_scalar * regime_scale)

                gross = float(np.sum(np.abs(cand_w)))
                if gross > self.max_leverage:
                    cand_w *= self.max_leverage / gross

                if self.min_weight_change > 0.0:
                    delta = np.abs(cand_w - target_w)
                    changed = (
                        (delta >= self.min_weight_change)
                        | (cand_w == 0.0)
                        | (target_w == 0.0)
                    )
                    target_w = np.where(changed, cand_w, target_w)
                    post_gross = float(np.sum(np.abs(target_w)))
                    if post_gross > self.max_leverage:
                        target_w *= self.max_leverage / post_gross
                else:
                    target_w = cand_w

            weights_arr[idx] = target_w * dd_scale

        return pd.DataFrame(weights_arr, index=prices.index, columns=prices.columns)
