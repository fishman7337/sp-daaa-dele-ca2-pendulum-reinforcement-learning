from __future__ import annotations

import pytest

from pendulum_dqn import EpsilonSchedule
from pendulum_dqn.training import EpisodeResult, write_history


def test_epsilon_schedule_decays_to_floor() -> None:
    schedule = EpsilonSchedule(start=1.0, minimum=0.1, decay=0.5)

    assert schedule.value(0) == pytest.approx(1.0)
    assert schedule.value(1) == pytest.approx(0.5)
    assert schedule.value(10) == pytest.approx(0.1)
    assert schedule.step(0.2) == pytest.approx(0.1)


def test_epsilon_schedule_rejects_invalid_config() -> None:
    with pytest.raises(ValueError):
        EpsilonSchedule(start=0.2, minimum=0.3)
    with pytest.raises(ValueError):
        EpsilonSchedule(decay=0)


def test_write_history_outputs_expected_csv(tmp_path) -> None:
    path = tmp_path / "history.csv"
    history = [
        EpisodeResult(episode=1, reward=-10.0, epsilon=1.0, steps=5, mean_loss=None),
        EpisodeResult(episode=2, reward=-5.0, epsilon=0.9, steps=5, mean_loss=0.25),
    ]

    write_history(history, path)

    assert path.read_text(encoding="utf-8").splitlines() == [
        "episode,reward,epsilon,steps,mean_loss",
        "1,-10.0,1.0,5,",
        "2,-5.0,0.9,5,0.25",
    ]
