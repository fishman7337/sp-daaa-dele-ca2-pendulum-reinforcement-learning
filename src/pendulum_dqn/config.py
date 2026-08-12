"""Typed configuration objects for repeatable experiments."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class EnvironmentConfig:
    """Gymnasium environment settings."""

    name: str = "Pendulum-v1"
    seed: int = 42
    action_bins: int = 40
    max_episode_steps: int = 200

    @classmethod
    def from_mapping(cls, data: dict[str, Any] | None) -> EnvironmentConfig:
        """Create an environment configuration from known mapping keys.

        Args:
            data: Configuration values, or ``None`` to use defaults.

        Returns:
            A validated environment configuration.
        """
        return _from_mapping(cls, data)


@dataclass(frozen=True)
class AgentConfig:
    """Shared DQN-family hyperparameters."""

    variant: str = "dqn"
    gamma: float = 0.99
    learning_rate: float = 0.001
    hidden_size: int = 64
    replay_size: int = 10_000
    min_replay: int = 1_000
    batch_size: int = 32
    update_target_every: int = 1
    n_atoms: int = 51
    v_min: float = -10.0
    v_max: float = 10.0
    priority_alpha: float = 0.6
    priority_beta: float = 0.4

    @classmethod
    def from_mapping(cls, data: dict[str, Any] | None) -> AgentConfig:
        """Create an agent configuration from known mapping keys.

        Args:
            data: Configuration values, or ``None`` to use defaults.

        Returns:
            A validated agent configuration.
        """
        return _from_mapping(cls, data)


@dataclass(frozen=True)
class TrainingConfig:
    """Training loop settings."""

    episodes: int = 500
    show_every: int = 10
    epsilon_start: float = 1.0
    epsilon_min: float = 0.05
    epsilon_decay: float = 0.995
    output_dir: str = "artifacts/runs/default"
    checkpoint_name: str = "best.weights.h5"
    history_name: str = "training_history.csv"

    def __post_init__(self) -> None:
        """Reject checkpoint names that current Keras cannot save as weights."""
        if not self.checkpoint_name.endswith(".weights.h5"):
            raise ValueError("checkpoint_name must end with '.weights.h5'")

    @classmethod
    def from_mapping(cls, data: dict[str, Any] | None) -> TrainingConfig:
        """Create a training configuration from known mapping keys.

        Args:
            data: Configuration values, or ``None`` to use defaults.

        Returns:
            A validated training configuration.
        """
        return _from_mapping(cls, data)


@dataclass(frozen=True)
class ProjectConfig:
    """Top-level experiment configuration."""

    environment: EnvironmentConfig = EnvironmentConfig()
    agent: AgentConfig = AgentConfig()
    training: TrainingConfig = TrainingConfig()

    @classmethod
    def from_mapping(cls, data: dict[str, Any] | None) -> ProjectConfig:
        """Create a project configuration from a nested mapping.

        Args:
            data: Nested environment, agent, and training configuration.

        Returns:
            A complete project configuration with defaults filled in.
        """
        data = data or {}
        return cls(
            environment=EnvironmentConfig.from_mapping(data.get("environment")),
            agent=AgentConfig.from_mapping(data.get("agent")),
            training=TrainingConfig.from_mapping(data.get("training")),
        )

    def to_dict(self) -> dict[str, Any]:
        """Return a serializable representation of the configuration."""
        return asdict(self)


def _from_mapping(cls: type[Any], data: dict[str, Any] | None) -> Any:
    data = data or {}
    allowed = {field.name for field in fields(cls)}
    values = {key: value for key, value in data.items() if key in allowed}
    return cls(**values)


def load_config(path: str | Path) -> ProjectConfig:
    """Load a YAML config into typed dataclasses."""
    yaml = _require_yaml()
    with Path(path).open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    return ProjectConfig.from_mapping(data)


def save_config(config: ProjectConfig, path: str | Path) -> None:
    """Write a typed config as YAML."""
    yaml = _require_yaml()
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config.to_dict(), handle, sort_keys=False)


def _require_yaml() -> Any:
    try:
        import yaml
    except ImportError as exc:  # pragma: no cover - dependency is in pyproject
        raise RuntimeError("Install PyYAML or use `pip install -e .` to load configs.") from exc
    return yaml
