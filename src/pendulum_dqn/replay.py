"""Replay buffers used by DQN-family agents."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Transition:
    """Represent one state transition stored for replay."""

    state: Any
    action: int
    reward: float
    next_state: Any
    done: bool

    def __iter__(self) -> Iterator[Any]:
        """Yield transition fields in replay-tuple order."""
        yield self.state
        yield self.action
        yield self.reward
        yield self.next_state
        yield self.done


TransitionLike = Transition | tuple[Any, int, float, Any, bool]


class ReplayBuffer:
    """Fixed-size uniform replay buffer."""

    def __init__(
        self,
        capacity: int,
        seed: int | None = None,
        rng: np.random.Generator | None = None,
    ) -> None:
        """Initialize a bounded uniform replay buffer.

        Args:
            capacity: Maximum number of retained transitions.
            seed: Seed used when constructing the default generator.
            rng: Optional caller-provided random-number generator.

        Raises:
            ValueError: If ``capacity`` is not positive.
        """
        if capacity <= 0:
            raise ValueError("Replay buffer capacity must be positive.")
        self.capacity = int(capacity)
        self._storage: deque[TransitionLike] = deque(maxlen=self.capacity)
        self._rng = rng or np.random.default_rng(seed)

    def add(self, transition: TransitionLike) -> None:
        """Append a transition, evicting the oldest item when full."""
        self._storage.append(transition)

    append = add

    def sample(self, batch_size: int) -> list[TransitionLike]:
        """Sample distinct transitions uniformly.

        Args:
            batch_size: Number of transitions to sample.

        Returns:
            Uniformly sampled transitions.

        Raises:
            ValueError: If the requested batch size is invalid or too large.
        """
        if batch_size <= 0:
            raise ValueError("Batch size must be positive.")
        if batch_size > len(self._storage):
            raise ValueError("Cannot sample more transitions than the buffer contains.")
        indices = self._rng.choice(len(self._storage), size=batch_size, replace=False)
        values = list(self._storage)
        return [values[int(index)] for index in indices]

    def clear(self) -> None:
        """Remove every stored transition."""
        self._storage.clear()

    def __len__(self) -> int:
        """Return the number of stored transitions."""
        return len(self._storage)

    def __iter__(self) -> Iterator[TransitionLike]:
        """Iterate over transitions from oldest to newest."""
        return iter(self._storage)


class PrioritizedReplayBuffer:
    """Proportional prioritized replay buffer."""

    def __init__(
        self,
        capacity: int,
        alpha: float = 0.6,
        seed: int | None = None,
        rng: np.random.Generator | None = None,
        epsilon: float = 1e-6,
    ) -> None:
        """Initialize proportional prioritized replay storage.

        Args:
            capacity: Maximum number of retained transitions.
            alpha: Strength of priority-based sampling.
            seed: Seed used when constructing the default generator.
            rng: Optional caller-provided random-number generator.
            epsilon: Positive floor added to priorities.

        Raises:
            ValueError: If capacity, alpha, or epsilon is invalid.
        """
        if capacity <= 0:
            raise ValueError("Prioritized replay capacity must be positive.")
        if alpha < 0:
            raise ValueError("Priority alpha must be non-negative.")
        if epsilon <= 0:
            raise ValueError("epsilon must be positive.")

        self.capacity = int(capacity)
        self.alpha = float(alpha)
        self.epsilon = float(epsilon)
        self._storage: list[TransitionLike | None] = [None] * self.capacity
        self._priorities = np.zeros(self.capacity, dtype=np.float64)
        self._position = 0
        self._size = 0
        self._rng = rng or np.random.default_rng(seed)

    @property
    def priorities(self) -> np.ndarray:
        """Return a copy of active transition priorities."""
        return self._priorities[: self._size].copy()

    def add(self, transition: TransitionLike, priority: float | None = None) -> None:
        """Add a transition with an explicit or current maximum priority."""
        max_priority = float(self.priorities.max()) if self._size else 1.0
        priority_value = max_priority if priority is None else max(float(priority), self.epsilon)
        self._storage[self._position] = transition
        self._priorities[self._position] = priority_value
        self._position = (self._position + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)

    append = add

    def sample(
        self, batch_size: int, beta: float = 0.4
    ) -> tuple[list[TransitionLike], np.ndarray, np.ndarray]:
        """Sample transitions and normalized importance weights.

        Args:
            batch_size: Number of transitions to sample.
            beta: Importance-sampling correction strength in ``[0, 1]``.

        Returns:
            Sampled transitions, storage indices, and float32 importance weights.

        Raises:
            ValueError: If the buffer is empty or an argument is invalid.
        """
        if batch_size <= 0:
            raise ValueError("Batch size must be positive.")
        if self._size == 0:
            raise ValueError("Cannot sample from an empty prioritized replay buffer.")
        if not 0 <= beta <= 1:
            raise ValueError("Importance-sampling beta must be in [0, 1].")

        priorities = np.maximum(self._priorities[: self._size], self.epsilon)
        scaled = priorities**self.alpha
        probabilities = scaled / scaled.sum()
        replace = batch_size > self._size
        indices = self._rng.choice(self._size, size=batch_size, replace=replace, p=probabilities)
        transitions = [self._storage[int(index)] for index in indices]
        weights = (self._size * probabilities[indices]) ** (-beta)
        weights = weights / weights.max()
        return transitions, indices.astype(np.int64), weights.astype(np.float32)  # type: ignore[return-value]

    def update_priorities(self, indices: np.ndarray, priorities: np.ndarray) -> None:
        """Replace priorities for sampled storage indices.

        Args:
            indices: Replay-buffer indices to update.
            priorities: Positive finite priority values.

        Raises:
            IndexError: If an index is outside active storage.
            ValueError: If array lengths differ or a priority is invalid.
        """
        if len(indices) != len(priorities):
            raise ValueError("Indices and priorities must have the same length.")
        for index, priority in zip(indices, priorities, strict=True):
            if not 0 <= int(index) < self._size:
                raise IndexError("Priority index out of range.")
            if priority <= 0 or not np.isfinite(priority):
                raise ValueError("Priorities must be positive finite values.")
            self._priorities[int(index)] = float(priority) + self.epsilon

    def update(self, indices: np.ndarray, priorities: np.ndarray) -> None:
        """Backward-compatible alias for `update_priorities`."""
        self.update_priorities(indices, priorities)

    def __len__(self) -> int:
        """Return the number of active transitions."""
        return self._size
