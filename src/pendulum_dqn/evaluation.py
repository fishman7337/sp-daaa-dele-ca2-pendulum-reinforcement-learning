"""Evaluation utilities for trained agents and training histories."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from pendulum_dqn.training import run_episode


def evaluate_agent(
    agent,
    env_name: str = "Pendulum-v1",
    *,
    episodes: int = 10,
    seed: int = 42,
    max_steps: int = 200,
) -> list[float]:
    """Evaluate an agent greedily and return episode rewards."""

    rewards = []
    for offset in range(episodes):
        result = run_episode(
            agent,
            env_name,
            epsilon=0.0,
            seed=seed + offset,
            train=False,
            max_steps=max_steps,
        )
        rewards.append(result.reward)
    return rewards


def summary_statistics(rewards: list[float] | np.ndarray) -> dict[str, float]:
    values = np.asarray(rewards, dtype=np.float64)
    if values.size == 0:
        raise ValueError("Cannot summarise an empty reward list.")
    return {
        "mean": float(values.mean()),
        "std": float(values.std(ddof=0)),
        "min": float(values.min()),
        "median": float(np.median(values)),
        "max": float(values.max()),
    }


def area_under_curve(rewards: list[float] | np.ndarray) -> float:
    values = np.asarray(rewards, dtype=np.float64)
    if values.size == 0:
        return 0.0
    return float(np.trapezoid(values, dx=1))


def load_history(path: str | Path) -> list[dict[str, float]]:
    rows: list[dict[str, float]] = []
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            rows.append(
                {
                    "episode": float(row["episode"]),
                    "reward": float(row["reward"]),
                }
            )
    return rows


def leaderboard_from_histories(
    paths: dict[str, str | Path], final_k: int = 20
) -> list[dict[str, float | str]]:
    leaderboard: list[dict[str, float | str]] = []
    for name, path in paths.items():
        rows = load_history(path)
        rewards = [row["reward"] for row in rows]
        tail = rewards[-final_k:] if len(rewards) >= final_k else rewards
        stats = summary_statistics(tail)
        leaderboard.append(
            {
                "model": name,
                "episodes": float(len(rewards)),
                "final_k_mean": stats["mean"],
                "final_k_std": stats["std"],
                "best_reward": max(rewards),
                "auc": area_under_curve(rewards),
            }
        )
    return sorted(leaderboard, key=lambda row: (row["final_k_mean"], row["auc"]), reverse=True)
