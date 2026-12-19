"""Transaction-cost sensitivity sweeps, walk-forward OOS validation, and parameter stability."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from quantforge.backtest.engine import BacktestConfig, BacktestEngine
from quantforge.risk.metrics import TRADING_DAYS_PER_YEAR, RiskMetrics, compute_risk_metrics
from quantforge.strategies.base import Strategy


def _format_index_label(value: Any) -> str:
    return str(value.date()) if hasattr(value, "date") else str(value)


@dataclass(frozen=True)
class CostSweepRow:
    """Single row of a transaction-cost & slippage sensitivity sweep."""

    strategy: str
    cost_bps: float
    slippage_bps: float
    total_bps: float
    cagr: float
    sharpe: float
    max_drawdown: float
    annual_turnover: float

    def to_dict(self) -> dict[str, float | str]:
        return {
            "strategy": self.strategy,
            "cost_bps": round(self.cost_bps, 2),
            "slippage_bps": round(self.slippage_bps, 2),
            "total_bps": round(self.total_bps, 2),
            "cagr": round(self.cagr, 4),
            "sharpe": round(self.sharpe, 3),
            "max_drawdown": round(self.max_drawdown, 4),
            "annual_turnover": round(self.annual_turnover, 2),
        }


@dataclass(frozen=True)
class WalkForwardFold:
    """Result for a single train -> out-of-sample walk-forward split."""

    fold: int
    train_start: str
    train_end: str
    test_start: str
    test_end: str
    selected_params: dict[str, Any]
    train_sharpe: float
    oos_cagr: float
    oos_sharpe: float
    oos_max_drawdown: float
    oos_turnover: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "fold": self.fold,
            "train_start": self.train_start,
            "train_end": self.train_end,
            "test_start": self.test_start,
            "test_end": self.test_end,
            "selected_params": self.selected_params,
            "train_sharpe": round(self.train_sharpe, 3),
            "oos_cagr": round(self.oos_cagr, 4),
            "oos_sharpe": round(self.oos_sharpe, 3),
            "oos_max_drawdown": round(self.oos_max_drawdown, 4),
            "oos_turnover": round(self.oos_turnover, 2),
        }


@dataclass(frozen=True)
class WalkForwardResult:
    """Aggregated out-of-sample walk-forward validation report."""

    folds: list[WalkForwardFold]
    oos_returns: pd.Series
    oos_metrics: RiskMetrics
    oos_annual_turnover: float
    param_selection_counts: dict[str, int]


def run_cost_sensitivity_sweep(
    prices: pd.DataFrame,
    strategies: Mapping[str, Strategy],
    cost_slippage_pairs_bps: Sequence[tuple[float, float]],
    risk_free_rate: float = 0.0,
) -> list[CostSweepRow]:
    """Evaluate strategies across a grid of (commission_bps, slippage_bps) assumptions."""
    zero_engine = BacktestEngine(
        BacktestConfig(cost_bps=0.0, slippage_bps=0.0, risk_free_rate=risk_free_rate)
    )
    rows: list[CostSweepRow] = []
    for label, strategy in strategies.items():
        base_res = zero_engine.run(prices, strategy)
        for cost_bps, slip_bps in cost_slippage_pairs_bps:
            if cost_bps < 0.0 or slip_bps < 0.0:
                raise ValueError("cost_bps and slippage_bps must be non-negative")
            total_rate = (cost_bps + slip_bps) / 10_000.0
            net_returns = base_res.gross_returns - base_res.daily_turnover * total_rate
            metrics = compute_risk_metrics(net_returns, risk_free_rate=risk_free_rate)
            rows.append(
                CostSweepRow(
                    strategy=label,
                    cost_bps=float(cost_bps),
                    slippage_bps=float(slip_bps),
                    total_bps=float(cost_bps + slip_bps),
                    cagr=metrics.cagr,
                    sharpe=metrics.sharpe,
                    max_drawdown=metrics.max_drawdown,
                    annual_turnover=base_res.annual_turnover,
                )
            )
    return rows


def estimate_breakeven_total_bps(
    prices: pd.DataFrame,
    strategy: Strategy,
) -> float | None:
    """Compute exact total cost+slippage (in bps) where net mean return hits zero.

    Returns ``None`` if gross mean daily return is <= 0 or turnover is zero.
    """
    res = BacktestEngine(BacktestConfig(cost_bps=0.0, slippage_bps=0.0)).run(prices, strategy)
    mean_gross = float(res.gross_returns.mean())
    mean_turnover = float(res.daily_turnover.mean())
    if mean_gross <= 0.0 or mean_turnover <= 1e-12:
        return None
    return (mean_gross / mean_turnover) * 10_000.0


def walk_forward_validate(
    prices: pd.DataFrame,
    param_grid: Sequence[dict[str, Any]],
    strategy_factory: Callable[[dict[str, Any]], Strategy],
    initial_train_bars: int = 252,
    test_bars: int = 100,
    warmup_bars: int = 150,
    expanding: bool = True,
    config: BacktestConfig | None = None,
) -> WalkForwardResult:
    """Run lookahead-free rolling or expanding walk-forward out-of-sample validation."""
    if not param_grid:
        raise ValueError("param_grid must be non-empty")
    if initial_train_bars <= warmup_bars:
        raise ValueError("initial_train_bars must be strictly greater than warmup_bars")
    if test_bars < 10:
        raise ValueError("test_bars must be at least 10")
    if len(prices) < initial_train_bars + test_bars:
        raise ValueError("prices length is insufficient for even one walk-forward fold")

    engine = BacktestEngine(config or BacktestConfig())
    folds: list[WalkForwardFold] = []
    oos_ret_parts: list[pd.Series] = []
    oos_turn_parts: list[pd.Series] = []
    selection_counts: dict[str, int] = {}

    split = initial_train_bars
    fold_idx = 1
    while split < len(prices):
        test_end = min(len(prices), split + test_bars)
        if test_end - split < 10:
            break

        train_start = 0 if expanding else max(0, split - initial_train_bars)
        train_prices = prices.iloc[train_start:split]

        best_params = dict(param_grid[0])
        best_train_sharpe = -np.inf
        for params in param_grid:
            strat = strategy_factory(params)
            train_res = engine.run(train_prices, strat)
            active_train = train_res.net_returns.iloc[warmup_bars:]
            train_metrics = compute_risk_metrics(
                active_train, risk_free_rate=engine.config.risk_free_rate
            )
            if train_metrics.sharpe > best_train_sharpe:
                best_train_sharpe = train_metrics.sharpe
                best_params = dict(params)

        oos_slice_start = max(0, split - warmup_bars)
        oos_window_prices = prices.iloc[oos_slice_start:test_end]
        prefix_len = split - oos_slice_start

        oos_res = engine.run(oos_window_prices, strategy_factory(best_params))
        oos_ret = oos_res.net_returns.iloc[prefix_len:]
        oos_turn = oos_res.daily_turnover.iloc[prefix_len:]
        oos_metrics = compute_risk_metrics(oos_ret, risk_free_rate=engine.config.risk_free_rate)
        oos_ann_turn = float(oos_turn.mean() * TRADING_DAYS_PER_YEAR)

        key = str(sorted(best_params.items()))
        selection_counts[key] = selection_counts.get(key, 0) + 1

        folds.append(
            WalkForwardFold(
                fold=fold_idx,
                train_start=_format_index_label(train_prices.index[0]),
                train_end=_format_index_label(train_prices.index[-1]),
                test_start=_format_index_label(oos_ret.index[0]),
                test_end=_format_index_label(oos_ret.index[-1]),
                selected_params=best_params,
                train_sharpe=float(best_train_sharpe),
                oos_cagr=oos_metrics.cagr,
                oos_sharpe=oos_metrics.sharpe,
                oos_max_drawdown=oos_metrics.max_drawdown,
                oos_turnover=oos_ann_turn,
            )
        )
        oos_ret_parts.append(oos_ret)
        oos_turn_parts.append(oos_turn)
        split = test_end
        fold_idx += 1

    full_oos_returns = pd.concat(oos_ret_parts)
    full_oos_turnover = float(pd.concat(oos_turn_parts).mean() * TRADING_DAYS_PER_YEAR)
    full_oos_metrics = compute_risk_metrics(
        full_oos_returns, risk_free_rate=engine.config.risk_free_rate
    )
    return WalkForwardResult(
        folds=folds,
        oos_returns=full_oos_returns,
        oos_metrics=full_oos_metrics,
        oos_annual_turnover=full_oos_turnover,
        param_selection_counts=selection_counts,
    )


def parameter_stability_grid(
    prices: pd.DataFrame,
    param_grid: Sequence[dict[str, Any]],
    strategy_factory: Callable[[dict[str, Any]], Strategy],
    warmup_bars: int = 126,
    config: BacktestConfig | None = None,
) -> list[dict[str, Any]]:
    """Evaluate every parameter configuration on a panel to measure robustness."""
    if not param_grid:
        raise ValueError("param_grid must be non-empty")
    if warmup_bars < 0 or warmup_bars >= len(prices):
        raise ValueError("warmup_bars must be in [0, len(prices))")

    engine = BacktestEngine(config or BacktestConfig())
    rows: list[dict[str, Any]] = []
    for params in param_grid:
        res = engine.run(prices, strategy_factory(params))
        active = res.net_returns.iloc[warmup_bars:]
        m = compute_risk_metrics(active, risk_free_rate=engine.config.risk_free_rate)
        turn = float(res.daily_turnover.iloc[warmup_bars:].mean() * TRADING_DAYS_PER_YEAR)
        rows.append(
            {
                **params,
                "cagr": round(m.cagr, 4),
                "sharpe": round(m.sharpe, 3),
                "sortino": round(m.sortino, 3),
                "max_drawdown": round(m.max_drawdown, 4),
                "annual_turnover": round(turn, 2),
            }
        )
    return rows
