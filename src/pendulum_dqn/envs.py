"""Compatibility wrappers for Gymnasium and legacy Gym environments."""

from __future__ import annotations

from typing import Any

import numpy as np


def _import_gym() -> Any:
    try:
        import gymnasium as gym

        return gym
    except ImportError:
        try:
            import gym

            return gym
        except ImportError as exc:
            msg = "Install gymnasium[classic-control] or gym to create Pendulum environments."
            raise ImportError(msg) from exc


def make_env(env_name: str = "Pendulum-v1", render_mode: str | None = None, **kwargs: Any) -> Any:
    """Create a Pendulum environment with Gymnasium-first compatibility."""

    gym = _import_gym()
    if render_mode is not None:
        kwargs = {**kwargs, "render_mode": render_mode}
    try:
        return gym.make(env_name, **kwargs)
    except TypeError:
        kwargs.pop("render_mode", None)
        return gym.make(env_name, **kwargs)


def reset_env(env: Any, seed: int | None = None) -> np.ndarray:
    """Return only the observation from either Gymnasium or legacy Gym reset."""

    if seed is None:
        result = env.reset()
    else:
        try:
            result = env.reset(seed=seed)
        except TypeError:
            env.seed(seed)
            result = env.reset()
    if isinstance(result, tuple):
        observation, _info = result
        return np.asarray(observation, dtype=np.float32)
    return np.asarray(result, dtype=np.float32)


def step_env(env: Any, action: np.ndarray) -> tuple[np.ndarray, float, bool, dict[str, Any]]:
    """Normalize Gymnasium and legacy Gym step return signatures."""

    result = env.step(action)
    if len(result) == 5:
        observation, reward, terminated, truncated, info = result
        done = bool(terminated or truncated)
    else:
        observation, reward, done, info = result
    return np.asarray(observation, dtype=np.float32), float(reward), bool(done), dict(info)
