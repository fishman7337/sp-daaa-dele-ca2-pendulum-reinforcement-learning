"""Compatibility helpers for Gymnasium and legacy Gym environments."""

from __future__ import annotations

import random
from typing import Any

import numpy as np


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and TensorFlow when available."""

    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf

        tf.random.set_seed(seed)
    except ImportError:
        return


def make_env(
    name: str = "Pendulum-v1", seed: int | None = None, render_mode: str | None = None
) -> Any:
    """Create a Gymnasium or Gym environment with API compatibility."""

    gym = _require_gym()
    kwargs: dict[str, Any] = {}
    if render_mode is not None:
        kwargs["render_mode"] = render_mode
    env = gym.make(name, **kwargs)
    if seed is not None:
        reset_env(env, seed=seed)
        if hasattr(env.action_space, "seed"):
            env.action_space.seed(seed)
    return env


def reset_env(env: Any, seed: int | None = None) -> tuple[np.ndarray, dict[str, Any]]:
    """Reset an environment across Gymnasium and legacy Gym APIs."""

    try:
        result = env.reset(seed=seed) if seed is not None else env.reset()
    except TypeError:
        result = env.reset()

    if isinstance(result, tuple) and len(result) == 2:
        state, info = result
        return np.asarray(state, dtype=np.float32), dict(info)
    return np.asarray(result, dtype=np.float32), {}


def step_env(env: Any, action: np.ndarray) -> tuple[np.ndarray, float, bool, dict[str, Any]]:
    """Step an environment across Gymnasium and legacy Gym APIs."""

    result = env.step(action)
    if len(result) == 5:
        state, reward, terminated, truncated, info = result
        done = bool(terminated or truncated)
        return np.asarray(state, dtype=np.float32), float(reward), done, dict(info)
    state, reward, done, info = result
    return np.asarray(state, dtype=np.float32), float(reward), bool(done), dict(info)


def _require_gym() -> Any:
    try:
        import gymnasium as gym

        return gym
    except ImportError:
        try:
            import gym

            return gym
        except ImportError as exc:
            raise RuntimeError("Install Gymnasium for RL runs: `pip install -e .[rl]`.") from exc
