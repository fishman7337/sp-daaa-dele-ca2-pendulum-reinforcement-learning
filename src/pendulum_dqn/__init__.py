"""Pendulum DQN MLOps Lab package."""

from pendulum_dqn.actions import ActionDiscretizer
from pendulum_dqn.config import AgentConfig, EnvironmentConfig, ProjectConfig, TrainingConfig
from pendulum_dqn.metrics import (
    area_under_curve,
    moving_average,
    summarise_rewards,
    summarize_rewards,
)
from pendulum_dqn.replay import PrioritizedReplayBuffer, ReplayBuffer, Transition
from pendulum_dqn.spaces import PendulumActionSpace, continuous_to_discrete, discrete_to_continuous
from pendulum_dqn.training import EpsilonSchedule

__all__ = [
    "ActionDiscretizer",
    "AgentConfig",
    "EpsilonSchedule",
    "EnvironmentConfig",
    "PendulumActionSpace",
    "PrioritizedReplayBuffer",
    "ProjectConfig",
    "ReplayBuffer",
    "Transition",
    "TrainingConfig",
    "area_under_curve",
    "continuous_to_discrete",
    "discrete_to_continuous",
    "moving_average",
    "summarise_rewards",
    "summarize_rewards",
]

__version__ = "0.1.0"
