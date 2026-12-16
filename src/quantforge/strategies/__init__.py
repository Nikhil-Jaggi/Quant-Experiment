"""Systematic quantitative strategies (Strategy-of-the-Week library)."""

from quantforge.strategies.base import Strategy
from quantforge.strategies.benchmark import BuyAndHoldBenchmark
from quantforge.strategies.composite import CompositeStrategy
from quantforge.strategies.week01_momentum import CrossSectionalMomentum
from quantforge.strategies.week02_pairs import (
    CointegratedPairsTrading,
    EngleGrangerResult,
    engle_granger_test,
    select_cointegrated_pairs,
)

__all__ = [
    "BuyAndHoldBenchmark",
    "CointegratedPairsTrading",
    "CompositeStrategy",
    "CrossSectionalMomentum",
    "EngleGrangerResult",
    "Strategy",
    "engle_granger_test",
    "select_cointegrated_pairs",
]
