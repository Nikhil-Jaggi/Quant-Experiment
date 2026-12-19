"""Lookahead-free vectorized backtesting engine with transaction costs & slippage."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from quantforge.risk.metrics import TRADING_DAYS_PER_YEAR, RiskMetrics, compute_risk_metrics
from quantforge.strategies.base import Strategy


@dataclass(frozen=True)
class BacktestConfig:
    """Execution assumptions for portfolio simulation."""

    cost_bps: float = 5.0
    slippage_bps: float = 2.0
    risk_free_rate: float = 0.0

    def __post_init__(self) -> None:
        if self.cost_bps < 0.0:
            raise ValueError("cost_bps must be non-negative")
        if self.slippage_bps < 0.0:
            raise ValueError("slippage_bps must be non-negative")

    @property
    def total_cost_rate(self) -> float:
        return (self.cost_bps + self.slippage_bps) / 10_000.0


@dataclass(frozen=True)
class BacktestResult:
    """Complete output of a strategy backtest run."""

    strategy_name: str
    gross_returns: pd.Series
    net_returns: pd.Series
    equity_curve: pd.Series
    weights: pd.DataFrame
    daily_turnover: pd.Series
    annual_turnover: float
    metrics: RiskMetrics

    def summary(self) -> dict[str, float | str]:
        return {
            "strategy": self.strategy_name,
            "cagr": round(self.metrics.cagr, 4),
            "annual_volatility": round(self.metrics.annual_volatility, 4),
            "sharpe": round(self.metrics.sharpe, 3),
            "sortino": round(self.metrics.sortino, 3),
            "calmar": round(self.metrics.calmar, 3),
            "max_drawdown": round(self.metrics.max_drawdown, 4),
            "var_95": round(self.metrics.var_95, 4),
            "cvar_95": round(self.metrics.cvar_95, 4),
            "annual_turnover": round(self.annual_turnover, 2),
        }


class BacktestEngine:
    """Simulates strategy returns with strict 1-bar execution lag and proportional costs."""

    def __init__(self, config: BacktestConfig | None = None) -> None:
        self.config = config or BacktestConfig()

    def run(self, prices: pd.DataFrame, strategy: Strategy) -> BacktestResult:
        if prices.empty or len(prices) < 2:
            raise ValueError("prices DataFrame must have at least 2 rows")
        if not np.isfinite(prices.to_numpy(dtype=float)).all():
            raise ValueError("prices must contain only finite values")

        asset_returns = prices.pct_change().fillna(0.0)
        raw_weights = strategy.generate_weights(prices)

        if list(raw_weights.columns) != list(prices.columns) or not raw_weights.index.equals(
            prices.index
        ):
            raise ValueError("strategy weights must match prices index and columns")
        if not np.isfinite(raw_weights.to_numpy(dtype=float)).all():
            raise ValueError("strategy weights must contain only finite values")

        # Shift by 1 bar so signal computed at close t executes on return from t to t+1.
        exec_weights = raw_weights.shift(1).fillna(0.0)
        gross_returns = (exec_weights * asset_returns).sum(axis=1)

        daily_turnover = exec_weights.diff().abs().sum(axis=1).fillna(0.0)
        cost_drag = daily_turnover * self.config.total_cost_rate
        net_returns = gross_returns - cost_drag

        equity_curve = (1.0 + net_returns).cumprod()
        annual_turnover = float(daily_turnover.mean() * TRADING_DAYS_PER_YEAR)
        metrics = compute_risk_metrics(net_returns, risk_free_rate=self.config.risk_free_rate)

        return BacktestResult(
            strategy_name=strategy.name,
            gross_returns=gross_returns,
            net_returns=net_returns,
            equity_curve=equity_curve,
            weights=exec_weights,
            daily_turnover=daily_turnover,
            annual_turnover=annual_turnover,
            metrics=metrics,
        )
