from __future__ import annotations

import numpy as np
import pytest

from pendulum_dqn import ActionDiscretizer
from pendulum_dqn.actions import continuous_to_discrete, discrete_to_continuous


def test_action_discretizer_maps_bounds() -> None:
    discretizer = ActionDiscretizer(n_actions=5, low=-2.0, high=2.0)

    assert discretizer.to_continuous(0) == pytest.approx(-2.0)
    assert discretizer.to_continuous(4) == pytest.approx(2.0)
    np.testing.assert_allclose(discretizer.to_action_array(2), np.array([0.0], dtype=np.float32))
    np.testing.assert_allclose(discretizer.as_env_action(2), np.array([0.0], dtype=np.float32))
    np.testing.assert_allclose(discretizer.action_values, discretizer.values)


def test_action_discretizer_round_trips_nearest_torque() -> None:
    discretizer = ActionDiscretizer(n_actions=5, low=-2.0, high=2.0)

    assert discretizer.to_discrete(-999.0) == 0
    assert discretizer.to_discrete(-0.2) == 2
    assert discretizer.to_discrete(np.array([1.7], dtype=np.float32)) == 4
    assert discretizer.to_discrete(discretizer.to_continuous(3)) == 3
    assert discrete_to_continuous(0, n_actions=5) == pytest.approx(-2.0)
    assert continuous_to_discrete(2.0, n_actions=5) == 4


def test_action_discretizer_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        ActionDiscretizer(n_actions=1)
    with pytest.raises(ValueError):
        ActionDiscretizer(low=2.0, high=-2.0)

    discretizer = ActionDiscretizer()
    with pytest.raises(IndexError):
        discretizer.to_continuous(discretizer.n_actions)
    with pytest.raises(ValueError):
        discretizer.to_discrete(np.array([0.0, 1.0]))
