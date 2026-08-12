"""Training loops for Pendulum DQN agents."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from pendulum_dqn.config import ProjectConfig
from pendulum_dqn.environment import make_env, reset_env, seed_everything, step_env


@dataclass(frozen=True)
class EpisodeResult:
    """Record the metrics produced by one environment episode."""

    episode: int
    reward: float
    epsilon: float
    steps: int
    mean_loss: float | None


@dataclass(frozen=True)
class EpsilonSchedule:
    """Exponential epsilon decay used by the coursework experiments."""

    start: float = 1.0
    minimum: float = 0.05
    decay: float = 0.995

    def __post_init__(self) -> None:
        """Validate epsilon bounds and the decay factor."""
        if not 0 <= self.minimum <= self.start <= 1:
            raise ValueError("epsilon values must satisfy 0 <= minimum <= start <= 1.")
        if not 0 < self.decay <= 1:
            raise ValueError("decay must be in (0, 1].")

    def value(self, episode: int) -> float:
        """Calculate epsilon for a zero-based episode index."""
        if episode < 0:
            raise ValueError("episode must be non-negative.")
        return max(self.minimum, self.start * (self.decay**episode))

    def step(self, current: float) -> float:
        """Decay a current epsilon value without crossing the minimum."""
        return max(self.minimum, current * self.decay)


def run_episode(
    agent,
    env_name: str,
    *,
    epsilon: float,
    seed: int | None = None,
    train: bool = True,
    render_mode: str | None = None,
    max_steps: int = 200,
) -> EpisodeResult:
    """Run one environment episode."""
    env = make_env(env_name, seed=seed, render_mode=render_mode)
    rng = np.random.default_rng(seed)
    state, _ = reset_env(env, seed=seed)
    total_reward = 0.0
    losses: list[float] = []
    steps = 0

    try:
        for _ in range(max_steps):
            action_index, _ = agent.select_action(state, epsilon=epsilon, rng=rng)
            action = agent.action_space.action_array(action_index)
            next_state, reward, done, _ = step_env(env, action)
            total_reward += reward
            steps += 1

            if train:
                agent.store_transition((state, action_index, reward, next_state, done))
                metrics = agent.train_step(episode_done=done)
                if metrics is not None:
                    losses.append(metrics.loss)

            state = next_state
            if done:
                break
    finally:
        env.close()

    mean_loss = float(np.mean(losses)) if losses else None
    return EpisodeResult(
        episode=0, reward=total_reward, epsilon=epsilon, steps=steps, mean_loss=mean_loss
    )


def train_agent(agent, config: ProjectConfig) -> list[EpisodeResult]:
    """Train an agent and write a CSV history file."""
    seed_everything(config.environment.seed)
    output_dir = Path(config.training.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    schedule = EpsilonSchedule(
        start=config.training.epsilon_start,
        minimum=config.training.epsilon_min,
        decay=config.training.epsilon_decay,
    )
    epsilon = schedule.value(0)
    history: list[EpisodeResult] = []
    best_reward = -float("inf")
    checkpoint_path = output_dir / config.training.checkpoint_name

    for episode in range(1, config.training.episodes + 1):
        result = run_episode(
            agent,
            config.environment.name,
            epsilon=epsilon,
            seed=config.environment.seed + episode,
            train=True,
            max_steps=config.environment.max_episode_steps,
        )
        result = EpisodeResult(
            episode=episode,
            reward=result.reward,
            epsilon=epsilon,
            steps=result.steps,
            mean_loss=result.mean_loss,
        )
        history.append(result)

        if result.reward > best_reward:
            best_reward = result.reward
            agent.main.save_weights(checkpoint_path)

        epsilon = schedule.step(epsilon)

    write_history(history, output_dir / config.training.history_name)
    return history


def write_history(history: list[EpisodeResult], path: str | Path) -> None:
    """Write episode results to a CSV history file.

    Args:
        history: Ordered episode results to persist.
        path: Destination CSV path; missing parent directories are created.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["episode", "reward", "epsilon", "steps", "mean_loss"]
        )
        writer.writeheader()
        for row in history:
            writer.writerow(
                {
                    "episode": row.episode,
                    "reward": row.reward,
                    "epsilon": row.epsilon,
                    "steps": row.steps,
                    "mean_loss": "" if row.mean_loss is None else row.mean_loss,
                }
            )
