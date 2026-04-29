# Experiment Guide

## Configuration

Default experiment settings are captured in `configs/default.yaml` and mirrored in
`pendulum_dqn.config.ProjectConfig`.

Important defaults:

- Environment: `Pendulum-v1`
- Observation size: 3
- Discrete actions: 40
- Torque range: -2.0 to 2.0
- Episodes: 500
- Replay size: 10000
- Minimum replay warmup: 1000
- Batch size: 32
- Gamma: 0.99

## Reusable Helpers

- `ActionDiscretizer` maps between DQN action indices and continuous torque values.
- `ReplayBuffer` and `PrioritizedReplayBuffer` support uniform and prioritized replay.
- `EpsilonSchedule` mirrors the exponential epsilon decay used in the notebook.
- `moving_average`, `area_under_curve`, and `summarize_rewards` support model
  comparisons.
- `make_env`, `reset_env`, and `step_env` smooth over Gymnasium and legacy Gym API
  differences.

## Artifact Policy

Training can produce large and machine-specific outputs, including model weights,
videos, tuning directories, CSV histories, and tracking stores. These belong under
`artifacts/`, `data/`, `models/`, or `reports/figures/` and are ignored by Git except
for `.gitkeep` placeholders.
