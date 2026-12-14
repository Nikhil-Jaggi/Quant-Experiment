"""Backtesting engine with next-bar execution and transaction cost modeling."""

from quantforge.backtest.engine import BacktestConfig, BacktestEngine, BacktestResult
from quantforge.backtest.validation import (
    CostSweepRow,
    WalkForwardFold,
    WalkForwardResult,
    estimate_breakeven_total_bps,
    parameter_stability_grid,
    run_cost_sensitivity_sweep,
    walk_forward_validate,
)

__all__ = [
    "BacktestConfig",
    "BacktestEngine",
    "BacktestResult",
    "CostSweepRow",
    "WalkForwardFold",
    "WalkForwardResult",
    "estimate_breakeven_total_bps",
    "parameter_stability_grid",
    "run_cost_sensitivity_sweep",
    "walk_forward_validate",
]
