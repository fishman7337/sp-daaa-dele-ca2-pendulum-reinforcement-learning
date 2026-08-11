"""TensorFlow network builders for DQN variants."""

from __future__ import annotations

from typing import Any

import numpy as np


def require_tensorflow() -> Any:
    """Import TensorFlow or raise an installation-focused error.

    Returns:
        The imported TensorFlow module.

    Raises:
        RuntimeError: If TensorFlow is unavailable.
    """
    try:
        import tensorflow as tf

        return tf
    except ImportError as exc:
        raise RuntimeError(
            "TensorFlow is required for agent training. Install RL extras with "
            "`pip install -e .[rl]` on a compatible Python version."
        ) from exc


def build_q_network(
    input_shape: int,
    n_actions: int,
    hidden_size: int = 64,
    name: str = "DQN",
):
    """Build the feed-forward Q-network used by the original notebook."""
    tf = require_tensorflow()
    inputs = tf.keras.Input(shape=(input_shape,), name="state")
    x = tf.keras.layers.Dense(hidden_size, activation="relu", name="hidden_1")(inputs)
    x = tf.keras.layers.Dense(hidden_size, activation="relu", name="hidden_2")(x)
    outputs = tf.keras.layers.Dense(n_actions, activation="linear", name="q_values")(x)
    return tf.keras.Model(inputs=inputs, outputs=outputs, name=name)


def build_dueling_q_network(
    input_shape: int,
    n_actions: int,
    hidden_size: int = 64,
    name: str = "DuelingDQN",
):
    """Build a dueling Q-network with value and advantage streams."""
    tf = require_tensorflow()
    inputs = tf.keras.Input(shape=(input_shape,), name="state")
    x = tf.keras.layers.Dense(hidden_size, activation="relu", name="hidden_1")(inputs)
    x = tf.keras.layers.Dense(hidden_size, activation="relu", name="hidden_2")(x)
    value = tf.keras.layers.Dense(1, activation="linear", name="value")(x)
    advantage = tf.keras.layers.Dense(n_actions, activation="linear", name="advantage")(x)

    def combine(streams):
        value_stream, advantage_stream = streams
        centered = advantage_stream - tf.reduce_mean(advantage_stream, axis=1, keepdims=True)
        return value_stream + centered

    outputs = tf.keras.layers.Lambda(combine, name="q_values")([value, advantage])
    return tf.keras.Model(inputs=inputs, outputs=outputs, name=name)


def build_distributional_dueling_network(
    input_shape: int,
    n_actions: int,
    hidden_size: int = 64,
    n_atoms: int = 51,
    name: str = "RainbowDQN",
):
    """Build a NoisyNet distributional dueling network."""
    tf = require_tensorflow()

    class NoisyDense(tf.keras.layers.Layer):
        def __init__(self, units: int, sigma_init: float = 0.5, **kwargs):
            super().__init__(**kwargs)
            self.units = int(units)
            self.sigma_init = float(sigma_init)

        def build(self, input_shape):
            input_dim = int(input_shape[-1])
            limit = 1 / np.sqrt(input_dim)
            self.mu_w = self.add_weight(
                shape=(input_dim, self.units),
                initializer=tf.keras.initializers.RandomUniform(-limit, limit),
                trainable=True,
                name="mu_w",
            )
            self.sigma_w = self.add_weight(
                shape=(input_dim, self.units),
                initializer=tf.keras.initializers.Constant(self.sigma_init / np.sqrt(input_dim)),
                trainable=True,
                name="sigma_w",
            )
            self.mu_b = self.add_weight(
                shape=(self.units,),
                initializer=tf.keras.initializers.RandomUniform(-limit, limit),
                trainable=True,
                name="mu_b",
            )
            self.sigma_b = self.add_weight(
                shape=(self.units,),
                initializer=tf.keras.initializers.Constant(self.sigma_init / np.sqrt(input_dim)),
                trainable=True,
                name="sigma_b",
            )

        def call(self, inputs, training=None):
            if training:
                eps_w = tf.random.normal(tf.shape(self.mu_w))
                eps_b = tf.random.normal(tf.shape(self.mu_b))
                weights = self.mu_w + self.sigma_w * eps_w
                bias = self.mu_b + self.sigma_b * eps_b
            else:
                weights = self.mu_w
                bias = self.mu_b
            return tf.matmul(inputs, weights) + bias

    inputs = tf.keras.Input(shape=(input_shape,), name="state")
    x = tf.keras.layers.Activation("linear")(inputs)
    x = tf.keras.layers.Activation("relu")(NoisyDense(hidden_size, name="noisy_1")(x))
    x = tf.keras.layers.Activation("relu")(NoisyDense(hidden_size, name="noisy_2")(x))
    value = NoisyDense(n_atoms, name="value")(x)
    advantage = NoisyDense(n_actions * n_atoms, name="advantage")(x)

    def combine(streams):
        value_stream, advantage_stream = streams
        advantage_stream = tf.reshape(advantage_stream, [-1, n_actions, n_atoms])
        centered = advantage_stream - tf.reduce_mean(advantage_stream, axis=1, keepdims=True)
        atoms = value_stream[:, None, :] + centered
        return tf.reshape(atoms, [-1, n_actions * n_atoms])

    outputs = tf.keras.layers.Lambda(combine, name="atom_logits")([value, advantage])
    return tf.keras.Model(inputs=inputs, outputs=outputs, name=name)


def atom_support(v_min: float = -10.0, v_max: float = 10.0, n_atoms: int = 51) -> np.ndarray:
    """Return the fixed categorical support used by C51-style agents."""
    if n_atoms < 2:
        raise ValueError("Distributional DQN requires at least two atoms.")
    if v_min >= v_max:
        raise ValueError("v_min must be lower than v_max.")
    return np.linspace(v_min, v_max, n_atoms, dtype=np.float32)
