import pandas as pd
import pytest

from quantforge.risk.metrics import compute_risk_metrics


def test_compute_risk_metrics_positive_series() -> None:
    returns = pd.Series([0.01, 0.02, -0.005, 0.015, 0.008] * 50)
    metrics = compute_risk_metrics(returns)

    assert metrics.cagr > 0.0
    assert metrics.sharpe > 0.0
    assert metrics.sortino > 0.0
    assert metrics.max_drawdown <= 0.0
    assert metrics.cvar_95 <= metrics.var_95
    assert 0.0 < metrics.win_rate < 1.0


def test_compute_risk_metrics_rejects_empty_series() -> None:
    with pytest.raises(ValueError, match="at least one"):
        compute_risk_metrics(pd.Series(dtype=float))
