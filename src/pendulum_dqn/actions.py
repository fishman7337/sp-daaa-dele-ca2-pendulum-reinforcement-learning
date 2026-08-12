"""Action-space discretisation helpers for Pendulum."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ActionDiscretizer:
    """Map between discrete DQN action indices and continuous Pendulum torque."""

    n_actions: int = 40
    low: float = -2.0
    high: float = 2.0

    def __post_init__(self) -> None:
        """Validate the number of actions and torque bounds."""
        if self.n_actions < 2:
            raise ValueError("n_actions must be at least 2.")
        if self.low >= self.high:
            raise ValueError("low must be less than high.")

    @property
    def values(self) -> np.ndarray:
        """Continuous torque values represented by each discrete index."""
        return np.linspace(self.low, self.high, self.n_actions, dtype=np.float32)

    @property
    def action_values(self) -> np.ndarray:
        """Backward-compatible alias for `values`."""
        return self.values

    def to_continuous(self, action_index: int) -> float:
        """Convert a discrete action index into a Pendulum torque."""
        if action_index < 0 or action_index >= self.n_actions:
            raise IndexError(f"action_index must be in [0, {self.n_actions - 1}].")
        return float(self.values[int(action_index)])

    def to_discrete(self, torque: float | np.ndarray) -> int:
        """Convert a continuous torque value into the nearest discrete action index."""
        torque_value = self._coerce_scalar(torque)
        clipped_torque = float(np.clip(torque_value, self.low, self.high))
        scaled = (clipped_torque - self.low) / (self.high - self.low)
        return int(round(scaled * (self.n_actions - 1)))

    def to_action_array(self, action_index: int) -> np.ndarray:
        """Return the one-element action array expected by Pendulum."""
        return np.asarray([self.to_continuous(action_index)], dtype=np.float32)

    def as_env_action(self, action_index: int) -> np.ndarray:
        """Backward-compatible alias for `to_action_array`."""
        return self.to_action_array(action_index)

    @staticmethod
    def _coerce_scalar(value: float | np.ndarray) -> float:
        array = np.asarray(value, dtype=np.float32)
        if array.size != 1:
            raise ValueError("torque must be a scalar or a single-value array.")
        return float(array.reshape(-1)[0])


def discrete_to_continuous(action_index: int, n_actions: int = 40) -> float:
    """Notebook-compatible wrapper for converting an index to torque."""
    return ActionDiscretizer(n_actions=n_actions).to_continuous(action_index)


def continuous_to_discrete(torque: float | np.ndarray, n_actions: int = 40) -> int:
    """Notebook-compatible wrapper for converting torque to an index."""
    return ActionDiscretizer(n_actions=n_actions).to_discrete(torque)
