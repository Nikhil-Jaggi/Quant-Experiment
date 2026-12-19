import numpy as np
import pytest

from quantforge.risk.controls import (
    CausalDrawdownBreaker,
    compute_vol_target_scalar,
    validate_drawdown_params,
)
from quantforge.risk.metrics import TRADING_DAYS_PER_YEAR


def test_validate_drawdown_params_and_defaults() -> None:
    assert validate_drawdown_params(-0.06, 0.5, None, 7.0) == pytest.approx(-0.03)
    assert validate_drawdown_params(None, 0.5, None, 0.0) is None

    with pytest.raises(ValueError, match="max_drawdown_limit"):
        validate_drawdown_params(0.0, 0.5, None, 7.0)
    with pytest.raises(ValueError, match="drawdown_scale"):
        validate_drawdown_params(-0.05, 1.5, None, 7.0)
    with pytest.raises(ValueError, match="drawdown_recovery"):
        validate_drawdown_params(-0.05, 0.5, -0.06, 7.0)
    with pytest.raises(ValueError, match="estimated_cost_bps"):
        validate_drawdown_params(-0.05, 0.5, None, -1.0)


def test_causal_drawdown_breaker_trips_and_recovers_with_hysteresis() -> None:
    breaker = CausalDrawdownBreaker(
        max_drawdown_limit=-0.05,
        drawdown_scale=0.25,
        drawdown_recovery=-0.02,
        estimated_cost_bps=0.0,
    )
    weights = np.array(
        [
            [1.0, 0.0],
            [1.0, 0.0],
            [1.0, 0.0],
            [1.0, 0.0],
            [1.0, 0.0],
        ]
    )
    rets = np.array(
        [
            [0.0, 0.0],
            [-0.03, 0.0],  # dd = -3% (not tripped)
            [-0.03, 0.0],  # equity = 0.9409 -> dd = -5.91% (tripped!)
            [0.02, 0.0],   # equity = 0.9597 -> dd = -4.03% (still < -2% recovery)
            [0.03, 0.0],   # equity = 0.9885 -> dd = -1.15% (recovered!)
        ]
    )

    assert breaker.update_step(weights, rets, 0) == 1.0
    assert breaker.update_step(weights, rets, 1) == 1.0
    assert breaker.update_step(weights, rets, 2) == pytest.approx(0.25)
    assert breaker.update_step(weights, rets, 3) == pytest.approx(0.25)
    assert breaker.update_step(weights, rets, 4) == 1.0


def test_compute_vol_target_scalar_bounds_and_stability() -> None:
    rng = np.random.default_rng(7)
    hist = rng.normal(0.0, 0.01, size=21)
    ann_vol = float(np.std(hist, ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR))
    scalar = compute_vol_target_scalar(hist, target_vol=0.06, max_leverage=2.0)
    assert scalar == pytest.approx(min(2.0, 0.06 / ann_vol))

    assert compute_vol_target_scalar(np.array([0.01]), 0.06, 1.5) == 1.0
    assert compute_vol_target_scalar(np.zeros(10), 0.06, 1.5) == 1.0
    assert compute_vol_target_scalar(np.array([1e-4, -1e-4] * 5), 0.50, 1.25) == 1.25
