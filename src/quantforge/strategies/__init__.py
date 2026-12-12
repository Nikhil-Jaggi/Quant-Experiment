"""Systematic quantitative strategies (Strategy-of-the-Week library)."""

from quantforge.strategies.base import Strategy
from quantforge.strategies.benchmark import BuyAndHoldBenchmark
from quantforge.strategies.week01_momentum import CrossSectionalMomentum

__all__ = ["BuyAndHoldBenchmark", "CrossSectionalMomentum", "Strategy"]
