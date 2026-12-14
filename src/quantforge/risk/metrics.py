"""Standardized portfolio performance and downside risk metrics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

TRADING_DAYS_PER_YEAR = 252


@dataclass(frozen=True)
class RiskMetrics:
    """Summary risk and return metrics for a daily strategy return series."""

    cagr: float
    annual_volatility: float
    sharpe: float
    sortino: float
    calmar: float
    max_drawdown: float
    var_95: float
    cvar_95: float
    win_rate: float


def compute_risk_metrics(
    returns: pd.Series,
    risk_free_rate: float = 0.0,
    periods_per_year: int = TRADING_DAYS_PER_YEAR,
) -> RiskMetrics:
    """Compute standardized annualized performance and tail-risk statistics."""
    clean = returns.dropna().astype(float)
    if clean.empty:
        raise ValueError("returns series must contain at least one non-NaN observation")

    n_periods = len(clean)
    equity = (1.0 + clean).cumprod()
    total_return = float(equity.iloc[-1])

    if total_return <= 0.0:
        cagr = -1.0
    else:
        cagr = float(total_return ** (periods_per_year / n_periods) - 1.0)

    daily_std = float(clean.std(ddof=1)) if n_periods > 1 else 0.0
    ann_vol = float(daily_std * np.sqrt(periods_per_year))

    excess_daily = clean - (risk_free_rate / periods_per_year)
    sharpe = (
        float(excess_daily.mean() / daily_std * np.sqrt(periods_per_year))
        if daily_std > 1e-12
        else 0.0
    )

    downside = excess_daily[excess_daily < 0.0]
    downside_std = float(np.sqrt(np.mean(downside**2))) if len(downside) > 0 else 0.0
    sortino = (
        float(excess_daily.mean() / downside_std * np.sqrt(periods_per_year))
        if downside_std > 1e-12
        else 0.0
    )

    running_peak = equity.cummax()
    drawdowns = equity / running_peak - 1.0
    max_drawdown = float(drawdowns.min())
    calmar = float(cagr / abs(max_drawdown)) if max_drawdown < -1e-12 else 0.0

    var_95 = float(np.quantile(clean.to_numpy(), 0.05))
    tail = clean[clean <= var_95]
    cvar_95 = float(tail.mean()) if len(tail) > 0 else var_95

    win_rate = float((clean > 0.0).mean())

    return RiskMetrics(
        cagr=cagr,
        annual_volatility=ann_vol,
        sharpe=sharpe,
        sortino=sortino,
        calmar=calmar,
        max_drawdown=max_drawdown,
        var_95=var_95,
        cvar_95=cvar_95,
        win_rate=win_rate,
    )
