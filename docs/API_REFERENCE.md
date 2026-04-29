# API Reference

## `pendulum_dqn.config`

Typed dataclasses for environment, agent, and training settings. Use
`load_config(path)` to read YAML into a `ProjectConfig`.

## `pendulum_dqn.spaces`

`PendulumActionSpace` converts between discrete action indices and continuous
torque values.

## `pendulum_dqn.replay`

`ReplayBuffer` implements uniform sampling. `PrioritizedReplayBuffer` implements
proportional prioritized replay.

## `pendulum_dqn.environment`

Adapters for Gymnasium and legacy Gym reset and step APIs.

## `pendulum_dqn.agents`

Agent classes:

- `DQNAgent`
- `DoubleDQNAgent`
- `DuelingDQNAgent`
- `RainbowDQNAgent`

Use `build_agent(env_config, agent_config)` to construct a variant from config.

## `pendulum_dqn.training`

`run_episode` runs one episode. `train_agent` runs a configured training loop and
writes a history CSV.

## `pendulum_dqn.evaluation`

Evaluation helpers for greedy rollouts, summary statistics, AUC, and leaderboard
generation.
