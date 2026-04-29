# Project Overview

Pendulum DQN Lab studies value-based reinforcement learning on the Pendulum control
environment. Pendulum has a continuous torque action space, so the notebook adapts
DQN by discretising torque values into a fixed action grid.

## Goals

- Keep the original ST1504 CA2 Part B notebook available for academic traceability.
- Break the notebook into smaller model-focused notebooks for easier review.
- Extract reusable, testable Python utilities from repeated notebook patterns.
- Add a maintainable MLOps baseline: tests, linting, security checks, dependency
  scanning, reproducible configuration, and artifact hygiene.

## Model Families

- DQN: baseline value-based agent with replay memory and target network updates.
- Double DQN: reduces over-estimation by decoupling action selection and target
  evaluation.
- Dueling DQN: separates state-value and advantage streams before combining Q-values.
- Rainbow-style DQN: combines dueling streams, noisy layers, prioritized replay, and
  distributional Q estimates in the notebook implementation.

## Modernization Notes

The original notebook mentions and uses `Pendulum-v0`, which is deprecated in modern
Gym releases. The package defaults to `Pendulum-v1` through Gymnasium-compatible
helpers while preserving the original notebook unchanged.
