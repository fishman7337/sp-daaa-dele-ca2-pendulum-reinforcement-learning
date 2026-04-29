from __future__ import annotations

import math

import numpy as np
import pytest

from pendulum_dqn import area_under_curve, moving_average, summarise_rewards, summarize_rewards
from pendulum_dqn.metrics import auc


def test_moving_average_uses_trailing_window() -> None:
    result = moving_average([1, 2, 3, 4], window=2)

    np.testing.assert_allclose(result, np.array([1.0, 1.5, 2.5, 3.5], dtype=np.float32))


def test_area_under_curve_handles_short_series() -> None:
    assert area_under_curve([]) == 0.0
    assert area_under_curve([4.2]) == 0.0
    assert area_under_curve([1, 2, 3]) == pytest.approx(4.0)
    assert auc([1, 2, 3]) == pytest.approx(4.0)


def test_summarize_rewards_handles_empty_and_non_empty_series() -> None:
    empty = summarize_rewards([])
    assert empty["episodes"] == 0.0
    assert math.isnan(empty["final_k_mean"])

    summary = summarize_rewards([1, 2, 3, 4], final_k=2)
    assert summary["episodes"] == 4.0
    assert summary["final_k_mean"] == pytest.approx(3.5)
    assert summary["best"] == pytest.approx(4.0)
    assert summarise_rewards([1, 2, 3, 4], final_k=2) == summary


def test_metrics_reject_invalid_windows() -> None:
    with pytest.raises(ValueError):
        moving_average([1, 2, 3], window=0)
    with pytest.raises(ValueError):
        summarize_rewards([1, 2, 3], final_k=0)
