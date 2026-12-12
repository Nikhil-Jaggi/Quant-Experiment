"""Systematic quantitative strategies (Strategy-of-the-Week library)."""

from quantforge.strategies.base import Strategy
from quantforge.strategies.week01_momentum import CrossSectionalMomentum

__all__ = ["CrossSectionalMomentum", "Strategy"]
