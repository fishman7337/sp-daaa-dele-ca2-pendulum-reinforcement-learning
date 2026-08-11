"""DQN-family agents extracted from the coursework notebook."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pendulum_dqn.config import AgentConfig, EnvironmentConfig
from pendulum_dqn.networks import (
    atom_support,
    build_distributional_dueling_network,
    build_dueling_q_network,
    build_q_network,
    require_tensorflow,
)
from pendulum_dqn.replay import PrioritizedReplayBuffer, ReplayBuffer, Transition
from pendulum_dqn.spaces import PendulumActionSpace


@dataclass
class TrainMetrics:
    """Record the loss and replay-buffer size from one training step."""

    loss: float
    replay_size: int


class DQNAgent:
    """Standard DQN with a target network and uniform replay."""

    def __init__(
        self,
        env_config: EnvironmentConfig | None = None,
        agent_config: AgentConfig | None = None,
        *,
        dueling: bool = False,
    ) -> None:
        """Initialize networks, optimizer, action space, and replay buffer.

        Args:
            env_config: Pendulum environment configuration.
            agent_config: DQN hyperparameters.
            dueling: Build dueling value and advantage streams when ``True``.
        """
        self.tf = require_tensorflow()
        self.env_config = env_config or EnvironmentConfig()
        self.config = agent_config or AgentConfig()
        self.action_space = PendulumActionSpace(bins=self.env_config.action_bins)
        self.input_shape = 3
        self.n_actions = self.env_config.action_bins
        self.replay = ReplayBuffer(self.config.replay_size, seed=self.env_config.seed)
        builder = build_dueling_q_network if dueling else build_q_network
        self.main = builder(self.input_shape, self.n_actions, self.config.hidden_size)
        self.target = builder(self.input_shape, self.n_actions, self.config.hidden_size)
        self.optimizer = self.tf.keras.optimizers.Adam(learning_rate=self.config.learning_rate)
        self.steps = 0
        self.sync_target()

    def sync_target(self) -> None:
        """Copy online-network weights into the target network."""
        self.target.set_weights(self.main.get_weights())

    def select_action(
        self,
        state: np.ndarray,
        epsilon: float = 0.0,
        rng: np.random.Generator | None = None,
    ) -> tuple[int, float]:
        """Select an epsilon-greedy action.

        Args:
            state: Current Pendulum observation.
            epsilon: Probability of choosing a random action.
            rng: Optional random-number generator for reproducibility.

        Returns:
            The discrete action index and corresponding continuous torque.
        """
        rng = rng or np.random.default_rng()
        if rng.random() < epsilon:
            action_index = int(rng.integers(0, self.n_actions))
        else:
            action_index = int(np.argmax(self.q_values(state)))
        return action_index, self.action_space.index_to_torque(action_index)

    def q_values(self, state: np.ndarray) -> np.ndarray:
        """Predict action values for one observation."""
        state_batch = np.asarray(state, dtype=np.float32).reshape(1, -1)
        return self.main(state_batch, training=False).numpy()[0]

    def store_transition(self, transition: Transition) -> None:
        """Normalize and append one transition to uniform replay."""
        state, action, reward, next_state, done = transition
        self.replay.append(
            (
                np.asarray(state, dtype=np.float32),
                int(action),
                float(reward),
                np.asarray(next_state, dtype=np.float32),
                bool(done),
            )
        )

    def train_step(self, episode_done: bool = False) -> TrainMetrics | None:
        """Update the online network from one replay batch.

        Args:
            episode_done: Force a target-network synchronization after the update.

        Returns:
            Training metrics, or ``None`` until replay contains enough samples.
        """
        if len(self.replay) < self.config.min_replay:
            return None

        batch = self.replay.sample(self.config.batch_size)
        states, actions, rewards, next_states, dones = _batch_arrays(batch)
        current_q = self.main(states, training=False).numpy()
        future_q = self._future_q(next_states)
        targets = current_q.copy()
        target_values = rewards + self.config.gamma * (1.0 - dones.astype(np.float32)) * future_q
        targets[np.arange(len(batch)), actions] = target_values

        with self.tf.GradientTape() as tape:
            predictions = self.main(states, training=True)
            loss = self.tf.reduce_mean(self.tf.square(targets - predictions))
        gradients = tape.gradient(loss, self.main.trainable_variables)
        self.optimizer.apply_gradients(zip(gradients, self.main.trainable_variables, strict=False))

        self.steps += 1
        if episode_done or self.steps % self.config.update_target_every == 0:
            self.sync_target()

        return TrainMetrics(loss=float(loss.numpy()), replay_size=len(self.replay))

    def _future_q(self, next_states: np.ndarray) -> np.ndarray:
        return np.max(self.target(next_states, training=False).numpy(), axis=1)


class DoubleDQNAgent(DQNAgent):
    """Double DQN action selection with target-network evaluation."""

    def _future_q(self, next_states: np.ndarray) -> np.ndarray:
        online_actions = np.argmax(self.main(next_states, training=False).numpy(), axis=1)
        target_q = self.target(next_states, training=False).numpy()
        return target_q[np.arange(len(next_states)), online_actions]


class DuelingDQNAgent(DQNAgent):
    """Dueling-network DQN."""

    def __init__(
        self,
        env_config: EnvironmentConfig | None = None,
        agent_config: AgentConfig | None = None,
    ) -> None:
        """Initialize a DQN agent with a dueling network architecture.

        Args:
            env_config: Pendulum environment configuration.
            agent_config: DQN hyperparameters.
        """
        super().__init__(
            env_config or EnvironmentConfig(),
            agent_config or AgentConfig(variant="dueling"),
            dueling=True,
        )


class RainbowDQNAgent:
    """Compact Rainbow-style agent with prioritized replay and C51 loss."""

    def __init__(
        self,
        env_config: EnvironmentConfig | None = None,
        agent_config: AgentConfig | None = None,
    ) -> None:
        """Initialize Rainbow networks and prioritized replay.

        Args:
            env_config: Pendulum environment configuration.
            agent_config: Rainbow hyperparameters.
        """
        self.tf = require_tensorflow()
        self.env_config = env_config or EnvironmentConfig()
        self.config = agent_config or AgentConfig(variant="rainbow")
        self.action_space = PendulumActionSpace(bins=self.env_config.action_bins)
        self.input_shape = 3
        self.n_actions = self.env_config.action_bins
        self.n_atoms = self.config.n_atoms
        self.v_min = self.config.v_min
        self.v_max = self.config.v_max
        self.support = self.tf.constant(atom_support(self.v_min, self.v_max, self.n_atoms))
        self.delta_z = (self.v_max - self.v_min) / (self.n_atoms - 1)
        self.replay = PrioritizedReplayBuffer(
            self.config.replay_size,
            alpha=self.config.priority_alpha,
            seed=self.env_config.seed,
        )
        self.main = build_distributional_dueling_network(
            self.input_shape,
            self.n_actions,
            self.config.hidden_size,
            self.n_atoms,
        )
        self.target = build_distributional_dueling_network(
            self.input_shape,
            self.n_actions,
            self.config.hidden_size,
            self.n_atoms,
        )
        self.optimizer = self.tf.keras.optimizers.Adam(learning_rate=self.config.learning_rate)
        self.steps = 0
        self.sync_target()

    def sync_target(self) -> None:
        """Copy online-network weights into the target network."""
        self.target.set_weights(self.main.get_weights())

    def select_action(
        self,
        state: np.ndarray,
        epsilon: float = 0.0,
        rng: np.random.Generator | None = None,
    ) -> tuple[int, float]:
        """Select an epsilon-greedy action from distributional values.

        Args:
            state: Current Pendulum observation.
            epsilon: Probability of choosing a random action.
            rng: Optional random-number generator for reproducibility.

        Returns:
            The discrete action index and corresponding continuous torque.
        """
        rng = rng or np.random.default_rng()
        if rng.random() < epsilon:
            action_index = int(rng.integers(0, self.n_actions))
        else:
            action_index = int(np.argmax(self.q_values(state)))
        return action_index, self.action_space.index_to_torque(action_index)

    def q_values(self, state: np.ndarray) -> np.ndarray:
        """Calculate expected action values from categorical distributions."""
        state_batch = np.asarray(state, dtype=np.float32).reshape(1, -1)
        logits = self.main(state_batch, training=False)
        logits = self.tf.reshape(logits, [-1, self.n_actions, self.n_atoms])
        probabilities = self.tf.nn.softmax(logits, axis=2)
        return self.tf.reduce_sum(probabilities * self.support, axis=2).numpy()[0]

    def store_transition(self, transition: Transition) -> None:
        """Normalize and append one transition to prioritized replay."""
        state, action, reward, next_state, done = transition
        self.replay.add(
            (
                np.asarray(state, dtype=np.float32),
                int(action),
                float(reward),
                np.asarray(next_state, dtype=np.float32),
                bool(done),
            )
        )

    def train_step(self, episode_done: bool = False) -> TrainMetrics | None:
        """Update the Rainbow network from prioritized replay.

        Args:
            episode_done: Force a target-network synchronization after the update.

        Returns:
            Training metrics, or ``None`` until replay contains enough samples.
        """
        if len(self.replay) < self.config.min_replay:
            return None

        batch, indices, weights = self.replay.sample(
            self.config.batch_size,
            beta=self.config.priority_beta,
        )
        states, actions, rewards, next_states, dones = _batch_arrays(batch)
        target_distribution = self._project_distribution(next_states, rewards, dones)
        action_tensor = self.tf.convert_to_tensor(actions, dtype=self.tf.int32)
        weights_tensor = self.tf.convert_to_tensor(weights, dtype=self.tf.float32)

        with self.tf.GradientTape() as tape:
            logits = self.main(states, training=True)
            logits = self.tf.reshape(logits, [-1, self.n_actions, self.n_atoms])
            action_logits = self.tf.gather(logits, action_tensor, axis=1, batch_dims=1)
            log_probabilities = self.tf.nn.log_softmax(action_logits, axis=1)
            per_sample_loss = -self.tf.reduce_sum(target_distribution * log_probabilities, axis=1)
            loss = self.tf.reduce_mean(weights_tensor * per_sample_loss)

        gradients = tape.gradient(loss, self.main.trainable_variables)
        self.optimizer.apply_gradients(zip(gradients, self.main.trainable_variables, strict=False))
        priorities = per_sample_loss.numpy() + 1e-6
        self.replay.update_priorities(indices, priorities)

        self.steps += 1
        if episode_done or self.steps % self.config.update_target_every == 0:
            self.sync_target()
        return TrainMetrics(loss=float(loss.numpy()), replay_size=len(self.replay))

    def _project_distribution(
        self,
        next_states: np.ndarray,
        rewards: np.ndarray,
        dones: np.ndarray,
    ):
        batch_size = len(next_states)
        next_logits_online = self.main(next_states, training=False)
        next_logits_online = self.tf.reshape(
            next_logits_online,
            [-1, self.n_actions, self.n_atoms],
        )
        online_probabilities = self.tf.nn.softmax(next_logits_online, axis=2)
        next_q = self.tf.reduce_sum(online_probabilities * self.support, axis=2)
        next_actions = self.tf.argmax(next_q, axis=1, output_type=self.tf.int32)

        next_logits_target = self.target(next_states, training=False)
        next_logits_target = self.tf.reshape(
            next_logits_target,
            [-1, self.n_actions, self.n_atoms],
        )
        next_probabilities = self.tf.nn.softmax(next_logits_target, axis=2)
        next_distribution = self.tf.gather(next_probabilities, next_actions, axis=1, batch_dims=1)

        rewards_t = self.tf.reshape(
            self.tf.convert_to_tensor(rewards, dtype=self.tf.float32), [-1, 1]
        )
        dones_t = self.tf.reshape(self.tf.convert_to_tensor(dones, dtype=self.tf.float32), [-1, 1])
        target_z = rewards_t + self.config.gamma * (1.0 - dones_t) * self.support[None, :]
        target_z = self.tf.clip_by_value(target_z, self.v_min, self.v_max)
        b = (target_z - self.v_min) / self.delta_z
        lower = self.tf.cast(self.tf.floor(b), self.tf.int32)
        upper = self.tf.cast(self.tf.math.ceil(b), self.tf.int32)

        offset = self.tf.reshape(self.tf.range(batch_size) * self.n_atoms, [-1, 1])
        lower_index = self.tf.reshape(offset + lower, [-1, 1])
        upper_index = self.tf.reshape(offset + upper, [-1, 1])
        equal_bins = self.tf.cast(self.tf.equal(lower, upper), self.tf.float32)
        lower_weight = next_distribution * (self.tf.cast(upper, self.tf.float32) - b + equal_bins)
        upper_weight = next_distribution * (b - self.tf.cast(lower, self.tf.float32))

        flat_size = batch_size * self.n_atoms
        lower_mass = self.tf.scatter_nd(
            lower_index, self.tf.reshape(lower_weight, [-1]), [flat_size]
        )
        upper_mass = self.tf.scatter_nd(
            upper_index, self.tf.reshape(upper_weight, [-1]), [flat_size]
        )
        return self.tf.reshape(lower_mass + upper_mass, [batch_size, self.n_atoms])


def build_agent(env_config: EnvironmentConfig, agent_config: AgentConfig):
    """Build the configured DQN-family agent.

    Args:
        env_config: Pendulum environment configuration.
        agent_config: Agent hyperparameters and variant name.

    Returns:
        An initialized DQN-family agent.

    Raises:
        ValueError: If the configured variant is unsupported.
    """
    variant = agent_config.variant.lower()
    if variant in {"dqn", "standard"}:
        return DQNAgent(env_config, agent_config)
    if variant in {"double", "double_dqn", "ddqn"}:
        return DoubleDQNAgent(env_config, agent_config)
    if variant in {"dueling", "dueling_dqn"}:
        return DuelingDQNAgent(env_config, agent_config)
    if variant in {"rainbow", "rainbow_dqn"}:
        return RainbowDQNAgent(env_config, agent_config)
    raise ValueError(f"Unknown agent variant: {agent_config.variant}")


def _batch_arrays(
    batch: list[Transition],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    states, actions, rewards, next_states, dones = zip(*batch, strict=True)
    return (
        np.asarray(states, dtype=np.float32),
        np.asarray(actions, dtype=np.int64),
        np.asarray(rewards, dtype=np.float32),
        np.asarray(next_states, dtype=np.float32),
        np.asarray(dones, dtype=np.float32),
    )
