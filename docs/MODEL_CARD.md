# Model Card

## Model Details

- Project: Pendulum DQN MLOps Lab
- Task: Learn a torque policy for `Pendulum-v1`
- Model families: DQN, Double DQN, Dueling DQN, Rainbow-style DQN
- Framework: TensorFlow Keras
- Environment API: Gymnasium preferred, legacy Gym supported through adapters

## Intended Use

This project is intended for educational reinforcement learning experimentation
and coursework review. It demonstrates action discretisation for a continuous
control environment and compares DQN-family variants.

## Out-of-Scope Use

Do not use this policy directly for real-world robotics, safety-critical
systems, finance, healthcare, or any physical control loop.

## Training Data

Training data is generated online from simulated environment interactions. No
external dataset or personal data is required.

## Metrics

Recommended metrics:

- episode return
- moving average return
- final-k mean return
- standard deviation of returns
- area under the learning curve
- random-policy baseline comparison

## Limitations

- DQN requires discretising the continuous torque action space.
- RL results can vary across seeds, TensorFlow versions, and environment
  versions.
- Full training can be slow on CPU-only machines.
- Notebook outputs may reflect a previous environment version, while the package
  defaults to `Pendulum-v1`.

## Ethical and Safety Notes

The environment is simulated and low-risk. The main governance risks are
academic integrity, reproducibility, and avoiding accidental release of local
artifacts or secrets.
