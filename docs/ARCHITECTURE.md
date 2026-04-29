# Architecture

## Overview

The project separates exploratory notebook work from reusable code:

- `notebooks/original/` keeps the submitted notebook intact.
- `notebooks/sections/` provides smaller notebook sections generated from the
  original.
- `src/pendulum_dqn/` contains reusable experiment code.
- `configs/` stores environment, agent, and training settings.
- `tests/` covers fast deterministic logic.

## Package Modules

- `config.py`: typed YAML configuration.
- `spaces.py`: Pendulum action discretisation.
- `environment.py`: Gymnasium and legacy Gym compatibility.
- `replay.py`: uniform and prioritized replay buffers.
- `networks.py`: TensorFlow model builders.
- `agents.py`: DQN, Double DQN, Dueling DQN, and Rainbow-style agents.
- `training.py`: episode and training loops.
- `evaluation.py`: evaluation summaries and leaderboards.
- `plotting.py`: learning curve plots.
- `cli.py`: command-line entry point.

## Design Choices

- TensorFlow and Gymnasium are optional extras so fast CI can test core logic
  without downloading heavy training dependencies.
- Training artifacts are written to ignored folders under `artifacts/`,
  `models/`, `logs/`, and `reports/figures/`.
- Notebook validation checks structure but does not execute training notebooks in
  CI because full RL runs are expensive and nondeterministic.
