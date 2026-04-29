import numpy as np
import pytest

from pendulum_dqn.spaces import PendulumActionSpace, continuous_to_discrete, discrete_to_continuous


def test_discrete_to_continuous_matches_notebook_formula():
    space = PendulumActionSpace(bins=40)

    assert space.index_to_torque(0) == pytest.approx(-2.0)
    assert space.index_to_torque(39) == pytest.approx(2.0)
    assert discrete_to_continuous(0, bins=40) == pytest.approx(-2.0)


def test_continuous_to_discrete_clips_out_of_range_torque():
    space = PendulumActionSpace(bins=40)

    assert space.torque_to_index(-10.0) == 0
    assert space.torque_to_index(10.0) == 39
    assert continuous_to_discrete(0.0, bins=40) in {19, 20}


def test_action_array_has_expected_shape_and_dtype():
    action = PendulumActionSpace(bins=5).action_array(2)

    assert action.shape == (1,)
    assert action.dtype == np.float32
    assert action[0] == pytest.approx(0.0)


def test_invalid_action_space_rejected():
    with pytest.raises(ValueError):
        PendulumActionSpace(bins=1)
