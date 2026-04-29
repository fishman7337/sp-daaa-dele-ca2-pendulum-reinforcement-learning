# Project Report

## Problem

The Pendulum control task requires applying torque so a pendulum remains upright.
The environment uses a continuous action space, while DQN expects discrete
actions. The project therefore discretises torque into bins and compares DQN
variants.

## Approach

- Set up `Pendulum-v1`.
- Collect random-agent trajectories for exploratory analysis.
- Discretise torque from `[-2, 2]` into fixed bins.
- Train and compare DQN-family agents:
  - standard DQN
  - Double DQN
  - Dueling DQN
  - Rainbow-style DQN
- Compare tuned and untuned histories using returns, moving averages, and area
  under the reward curve.

## Engineering Improvements

- Moved reusable logic into `src/pendulum_dqn/`.
- Added configs for repeatable experiments.
- Added tests for deterministic core logic.
- Added CI and security workflows.
- Added artifact hygiene so generated outputs do not bloat the repo.

## Review Notes

The original notebook remains the source academic artifact. The package
modernises the workflow around it and updates environment defaults to
`Pendulum-v1`.
