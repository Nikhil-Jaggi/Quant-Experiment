"""QuantForge — Quantitative research, optimization, and weekly strategy backtesting."""

from quantforge.backtest.engine import BacktestConfig, BacktestEngine, BacktestResult
from quantforge.data.synthetic import MarketConfig, SyntheticMarket, generate_correlated_market
from quantforge.risk.metrics import RiskMetrics, compute_risk_metrics
from quantforge.strategies.base import Strategy

__all__ = [
    "BacktestConfig",
    "BacktestEngine",
    "BacktestResult",
    "MarketConfig",
    "RiskMetrics",
    "Strategy",
    "SyntheticMarket",
    "compute_risk_metrics",
    "generate_correlated_market",
]
