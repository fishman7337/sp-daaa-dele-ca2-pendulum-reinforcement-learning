from __future__ import annotations

import numpy as np
import pytest

from pendulum_dqn import PrioritizedReplayBuffer, ReplayBuffer, Transition


def make_transition(index: int) -> Transition:
    state = np.array([index, 0.0, 0.0], dtype=np.float32)
    next_state = state + 1
    return Transition(
        state=state, action=index, reward=float(index), next_state=next_state, done=False
    )


def test_replay_buffer_samples_without_replacement() -> None:
    rng = np.random.default_rng(7)
    buffer = ReplayBuffer(capacity=4, rng=rng)
    for index in range(4):
        buffer.add(make_transition(index))

    sample = buffer.sample(3)
    buffer.clear()

    assert len(sample) == 3
    assert len({transition.action for transition in sample}) == 3
    assert len(buffer) == 0


def test_transition_can_be_unpacked_like_notebook_tuple() -> None:
    transition = make_transition(1)
    state, action, reward, next_state, done = transition

    np.testing.assert_allclose(state, np.array([1.0, 0.0, 0.0], dtype=np.float32))
    assert action == 1
    assert reward == 1.0
    np.testing.assert_allclose(next_state, np.array([2.0, 1.0, 1.0], dtype=np.float32))
    assert done is False


def test_replay_buffer_rejects_oversampling() -> None:
    buffer = ReplayBuffer(capacity=2)
    buffer.append(make_transition(1))

    with pytest.raises(ValueError):
        buffer.sample(2)


def test_prioritized_replay_buffer_samples_and_updates_priorities() -> None:
    rng = np.random.default_rng(3)
    buffer = PrioritizedReplayBuffer(capacity=3, rng=rng)
    for index in range(3):
        buffer.add(make_transition(index))

    samples, indices, weights = buffer.sample(batch_size=2, beta=0.5)
    buffer.update(indices, np.array([2.0, 3.0], dtype=np.float32))

    assert len(samples) == 2
    assert indices.shape == (2,)
    assert weights.shape == (2,)
    assert np.all(weights <= 1.0)
    assert np.all(buffer.priorities > 0)


def test_prioritized_replay_buffer_rejects_bad_inputs() -> None:
    buffer = PrioritizedReplayBuffer(capacity=2)

    with pytest.raises(ValueError):
        buffer.sample(batch_size=1)

    buffer.add(make_transition(0))
    with pytest.raises(ValueError):
        buffer.sample(batch_size=0)
    with pytest.raises(ValueError):
        buffer.sample(batch_size=1, beta=2.0)
    with pytest.raises(ValueError):
        buffer.update(np.array([0]), np.array([0.0]))
    with pytest.raises(ValueError):
        buffer.update(np.array([0, 1]), np.array([1.0]))
    with pytest.raises(IndexError):
        buffer.update(np.array([1]), np.array([1.0]))


def test_replay_buffers_reject_invalid_configuration() -> None:
    with pytest.raises(ValueError):
        ReplayBuffer(capacity=0)
    with pytest.raises(ValueError):
        PrioritizedReplayBuffer(capacity=0)
    with pytest.raises(ValueError):
        PrioritizedReplayBuffer(capacity=2, alpha=-1)
    with pytest.raises(ValueError):
        PrioritizedReplayBuffer(capacity=2, epsilon=0)
