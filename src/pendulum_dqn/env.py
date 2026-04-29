"""Environment helpers with Gymnasium/Gym API compatibility."""

from __future__ import annotations

from typing import Any

import numpy as np


def _load_gym() -> Any:
    try:
        import gymnasium as gym

        return gym
    except ImportError:
        try:
            import gym

            return gym
        except ImportError as exc:
            raise RuntimeError("Install the RL extras first: pip install -e '.[rl]'") from exc


def make_env(
    env_id: str = "Pendulum-v1", render_mode: str | None = None, seed: int | None = None
) -> Any:
    """Create a Pendulum environment and seed it when requested."""

    gym = _load_gym()
    kwargs: dict[str, Any] = {}
    if render_mode is not None:
        kwargs["render_mode"] = render_mode

    env = gym.make(env_id, **kwargs)

    if seed is not None:
        reset_env(env, seed=seed)
        if hasattr(env.action_space, "seed"):
            env.action_space.seed(seed)

    return env


def reset_env(env: Any, seed: int | None = None) -> np.ndarray:
    """Reset an environment across old and new Gym APIs."""

    try:
        result = env.reset(seed=seed) if seed is not None else env.reset()
    except TypeError:
        if seed is not None and hasattr(env, "seed"):
            env.seed(seed)
        result = env.reset()

    observation = result[0] if isinstance(result, tuple) else result
    return np.asarray(observation, dtype=np.float32)


def step_env(env: Any, action: np.ndarray) -> tuple[np.ndarray, float, bool, dict[str, Any]]:
    """Step an environment across old and new Gym APIs."""

    result = env.step(action)
    if len(result) == 5:
        observation, reward, terminated, truncated, info = result
        done = bool(terminated or truncated)
    else:
        observation, reward, done, info = result
    return np.asarray(observation, dtype=np.float32), float(reward), bool(done), dict(info)
