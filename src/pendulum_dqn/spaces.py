"""Action-space helpers for discretising Pendulum torque."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PendulumActionSpace:
    """Map discrete DQN actions to the continuous Pendulum torque range."""

    bins: int = 40
    low: float = -2.0
    high: float = 2.0

    def __post_init__(self) -> None:
        """Validate the action-bin count and torque bounds."""
        if self.bins < 2:
            raise ValueError("PendulumActionSpace requires at least two action bins.")
        if self.low >= self.high:
            raise ValueError("Action-space low bound must be lower than high bound.")

    def index_to_torque(self, action_index: int) -> float:
        """Convert a discrete action index into a continuous torque value."""
        if not 0 <= int(action_index) < self.bins:
            raise ValueError(f"Action index must be in [0, {self.bins - 1}].")
        fraction = int(action_index) / (self.bins - 1)
        return float(self.low + fraction * (self.high - self.low))

    def torque_to_index(self, torque: float) -> int:
        """Convert a continuous torque value into the nearest discrete index."""
        clipped = self.clip_torque(torque)
        fraction = (clipped - self.low) / (self.high - self.low)
        return int(round(fraction * (self.bins - 1)))

    def clip_torque(self, torque: float) -> float:
        """Clip a torque value to the configured environment bounds."""
        return float(np.clip(float(torque), self.low, self.high))

    def action_array(
        self, action_index_or_torque: int | float, *, is_index: bool = True
    ) -> np.ndarray:
        """Build the one-element action array expected by Pendulum.

        Args:
            action_index_or_torque: Discrete action index or continuous torque.
            is_index: Interpret the input as an index when ``True``.

        Returns:
            A float32 array containing the bounded torque.
        """
        torque = (
            self.index_to_torque(int(action_index_or_torque))
            if is_index
            else self.clip_torque(float(action_index_or_torque))
        )
        return np.asarray([torque], dtype=np.float32)

    def all_torques(self) -> np.ndarray:
        """Return every continuous torque represented by the action space."""
        return np.linspace(self.low, self.high, self.bins, dtype=np.float32)


def discrete_to_continuous(action_index: int, bins: int = 40) -> float:
    """Notebook-compatible helper for discrete-to-continuous conversion."""
    return PendulumActionSpace(bins=bins).index_to_torque(action_index)


def continuous_to_discrete(torque: float, bins: int = 40) -> int:
    """Notebook-compatible helper for continuous-to-discrete conversion."""
    return PendulumActionSpace(bins=bins).torque_to_index(torque)
