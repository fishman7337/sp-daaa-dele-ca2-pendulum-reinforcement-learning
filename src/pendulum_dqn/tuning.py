"""Keras Tuner integration for short reinforcement-learning sweeps."""

from __future__ import annotations

from typing import Any

import numpy as np

from pendulum_dqn.actions import ActionDiscretizer
from pendulum_dqn.agents import DQN, DoubleDQN, DuelingDQN, RainbowDQN
from pendulum_dqn.training import run_episode

TUNABLE_AGENTS = {
    "dqn": DQN,
    "double-dqn": DoubleDQN,
    "dueling-dqn": DuelingDQN,
    "rainbow-dqn": RainbowDQN,
}


def _require_keras_tuner() -> Any:
    try:
        import keras_tuner as kt

        return kt
    except ImportError as exc:
        raise RuntimeError("keras-tuner is required for hyperparameter search.") from exc


def create_tuner(
    agent_kind: str,
    env_id: str = "Pendulum-v1",
    episodes_per_trial: int = 30,
    max_trials: int = 20,
    seed: int = 42,
    directory: str = "artifacts/tuner",
    project_name: str | None = None,
) -> Any:
    """Create a Keras Tuner that scores agents by recent mean return."""

    kt = _require_keras_tuner()
    agent_class = TUNABLE_AGENTS[agent_kind]
    project = project_name or f"{agent_kind}-tuning"
    discretizer = ActionDiscretizer()

    class AgentTuner(kt.Tuner):
        def run_trial(self, trial: Any, *args: Any, **kwargs: Any) -> None:
            hidden_size = trial.hyperparameters.Int(
                "hidden_size", min_value=32, max_value=128, step=32
            )
            learning_rate = trial.hyperparameters.Float(
                "learning_rate",
                min_value=1e-4,
                max_value=1e-2,
                sampling="log",
            )
            agent = agent_class(hidden_size=hidden_size, learning_rate=learning_rate)

            epsilon = 1.0
            rewards: list[float] = []
            for episode in range(episodes_per_trial):
                reward = run_episode(
                    agent=agent,
                    env_id=env_id,
                    discretizer=discretizer,
                    epsilon=epsilon,
                    train=True,
                    seed=seed + episode,
                    max_steps=200,
                )
                rewards.append(reward)
                epsilon = max(0.05, epsilon * 0.995)

            score = float(np.mean(rewards[-5:]))
            self.oracle.update_trial(trial.trial_id, {"score": score})
            trial.score = score

    oracle = kt.oracles.BayesianOptimizationOracle(
        objective=kt.Objective("score", direction="max"),
        max_trials=max_trials,
        seed=seed,
    )
    return AgentTuner(oracle=oracle, hypermodel=None, directory=directory, project_name=project)
