# Pendulum Reinforcement Learning

## Project Overview
This project implements **Deep Q-Network (DQN)** and its variants to solve the **Pendulum-v1** environment from OpenAI Gym. The Pendulum task requires balancing a pendulum upright by applying torque, making it a continuous control problem. The approach discretises the action space to adapt DQN to this environment.

## Features
- **Environment Setup**
  - OpenAI Gym **Pendulum-v1** environment
  - State representation: `[cos(θ), sin(θ), θ̇]`
  - Action space discretisation for DQN compatibility
- **DQN Architecture**
  - Fully connected layers with ReLU activations
  - Target network updates for stabilised learning
- **Training Process**
  - Epsilon-greedy exploration
  - Experience replay buffer
  - Reward normalisation
- **Evaluation**
  - Episode reward tracking
  - Loss curve visualisations
  - Side-by-side performance comparison for tuned vs. non-tuned models

## Key Insights
- Action space discretisation allows DQN to operate on continuous control problems.
- Hyperparameter tuning significantly improves convergence speed and stability.
- Tuned agents maintain higher rewards and exhibit more stable performance.

## Tech Stack
- **Python** (TensorFlow/Keras, NumPy, Matplotlib)
- **OpenAI Gym** for environment simulation
- **Jupyter Notebook** for experimentation
