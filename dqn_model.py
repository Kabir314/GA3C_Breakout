#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TensorFlow implementation of the GA3C network.

The original repository (GA3C) separates the neural network into its own module
that exposes predict/train/save/load helpers.  We mirror that approach here so
that the agent can coordinate predictor and trainer threads without importing
from the reference folder.
"""
import os
import threading
from typing import Tuple

import numpy as np
import tensorflow as tf

tf.compat.v1.disable_eager_execution()


class DQN:
    """
    Shared policy/value network used by GA3C.

    The network matches the architecture described in the A3C paper and the
    reference GA3C implementation:
        - Two convolutional layers
        - One fully-connected layer with 256 units
        - Policy (softmax logits) head
        - Value head
    """

    def __init__(
        self,
        num_actions: int,
        input_shape: Tuple[int, int, int] = (84, 84, 4),
        learning_rate: float = 3e-4,
        entropy_beta: float = 0.01,
        value_loss_weight: float = 0.5,
        grad_clip_norm: float = 40.0,
        rmsprop_decay: float = 0.99,
        rmsprop_momentum: float = 0.0,
        rmsprop_epsilon: float = 0.1,
        checkpoint_dir: str = "checkpoints_ga3c",
    ) -> None:
        self.num_actions = num_actions
        self.input_shape = input_shape
        self.checkpoint_dir = checkpoint_dir
        self.learning_rate_value = learning_rate
        self.entropy_beta_value = entropy_beta
        self.value_loss_weight = value_loss_weight
        self.grad_clip_norm = grad_clip_norm
        self.rmsprop_decay = rmsprop_decay
        self.rmsprop_momentum = rmsprop_momentum
        self.rmsprop_epsilon = rmsprop_epsilon

        os.makedirs(self.checkpoint_dir, exist_ok=True)

        self.graph = tf.Graph()
        with self.graph.as_default():
            self._build_network()
            self.session = tf.compat.v1.Session(
                graph=self.graph,
                config=tf.compat.v1.ConfigProto(
                    allow_soft_placement=True,
                    gpu_options=tf.compat.v1.GPUOptions(allow_growth=True),
                ),
            )
            self.session.run(tf.compat.v1.global_variables_initializer())
            self.saver = tf.compat.v1.train.Saver(max_to_keep=5)

        self._run_lock = threading.Lock()

    def _build_network(self) -> None:
        height, width, channels = self.input_shape
        weight_init = tf.keras.initializers.VarianceScaling(scale=2.0)

        conv_layer = tf.keras.layers.Conv2D
        dense_layer = tf.keras.layers.Dense

        self.states_ph = tf.compat.v1.placeholder(
            tf.float32, shape=[None, height, width, channels], name="states"
        )
        self.returns_ph = tf.compat.v1.placeholder(
            tf.float32, shape=[None], name="returns"
        )
        self.actions_ph = tf.compat.v1.placeholder(
            tf.float32, shape=[None, self.num_actions], name="actions"
        )
        self.lr_ph = tf.compat.v1.placeholder(tf.float32, shape=[], name="learning_rate")
        self.beta_ph = tf.compat.v1.placeholder(tf.float32, shape=[], name="entropy_beta")

        x = self.states_ph

        # Convolutional torso identical to the GA3C paper setup.
        conv1 = conv_layer(
            filters=16,
            kernel_size=8,
            strides=4,
            activation="relu",
            padding="valid",
            kernel_initializer=weight_init,
            name="conv1",
        )(x)
        conv2 = conv_layer(
            filters=32,
            kernel_size=4,
            strides=2,
            activation="relu",
            padding="valid",
            kernel_initializer=weight_init,
            name="conv2",
        )(conv1)

        conv2_shape = conv2.shape.as_list()
        flat_dim = int(np.prod(conv2_shape[1:]))
        flattened = tf.reshape(conv2, shape=[-1, flat_dim], name="flatten")

        dense = dense_layer(
            units=256,
            activation="relu",
            kernel_initializer=weight_init,
            name="fc1",
        )(flattened)

        self.logits = dense_layer(
            units=self.num_actions,
            activation=None,
            kernel_initializer=weight_init,
            name="policy_logits",
        )(dense)
        self.policy = tf.nn.softmax(self.logits, axis=-1, name="policy")

        value_head = dense_layer(
            units=1,
            activation=None,
            kernel_initializer=weight_init,
            name="value",
        )(dense)
        self.value = tf.squeeze(value_head, axis=1, name="value_squeezed")

        log_policy = tf.nn.log_softmax(self.logits, axis=-1)
        selected_log_prob = tf.reduce_sum(log_policy * self.actions_ph, axis=1)
        advantages = self.returns_ph - tf.stop_gradient(self.value)
        policy_loss = -tf.reduce_mean(selected_log_prob * advantages, name="policy_loss")

        value_loss = (
            self.value_loss_weight
            * tf.reduce_mean(tf.square(self.returns_ph - self.value))
        )

        entropy = -tf.reduce_mean(
            tf.reduce_sum(self.policy * log_policy, axis=1), name="entropy"
        )

        self.total_loss = policy_loss + value_loss - self.beta_ph * entropy
        self.policy_loss = policy_loss
        self.value_loss = value_loss
        self.entropy = entropy

        optimizer = tf.compat.v1.train.RMSPropOptimizer(
            learning_rate=self.lr_ph,
            decay=self.rmsprop_decay,
            momentum=self.rmsprop_momentum,
            epsilon=self.rmsprop_epsilon,
        )

        gradients, variables = zip(
            *optimizer.compute_gradients(self.total_loss, var_list=tf.compat.v1.trainable_variables())
        )
        if self.grad_clip_norm is not None:
            gradients, _ = tf.clip_by_global_norm(gradients, self.grad_clip_norm)
        self.train_op = optimizer.apply_gradients(zip(gradients, variables))

    def predict(self, states: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Run a forward pass and return policy probabilities and value estimates.
        """
        feed = {self.states_ph: states}
        with self._run_lock:
            policy, value = self.session.run([self.policy, self.value], feed_dict=feed)
        return policy, value

    def train_batch(
        self,
        states: np.ndarray,
        returns: np.ndarray,
        actions: np.ndarray,
        learning_rate: float,
        beta: float,
    ) -> Tuple[float, float, float, float]:
        """
        Train on a batch of experience and return loss components
        (total, policy, value, entropy).
        """
        feed = {
            self.states_ph: states,
            self.returns_ph: returns,
            self.actions_ph: actions,
            self.lr_ph: learning_rate,
            self.beta_ph: beta,
        }
        with self._run_lock:
            total_loss, policy_loss, value_loss, entropy, _ = self.session.run(
                [
                    self.total_loss,
                    self.policy_loss,
                    self.value_loss,
                    self.entropy,
                    self.train_op,
                ],
                feed_dict=feed,
            )
        return float(total_loss), float(policy_loss), float(value_loss), float(entropy)

    def save(self, global_step: int) -> str:
        """
        Persist model weights, returning the checkpoint path.
        """
        with self._run_lock:
            path = self.saver.save(
                self.session,
                os.path.join(self.checkpoint_dir, "ga3c"),
                global_step=global_step,
            )
        return path

    def load_latest(self) -> bool:
        """
        Load the most recent checkpoint. Returns False if none are found.
        """
        latest = tf.train.latest_checkpoint(self.checkpoint_dir)
        if latest is None:
            return False
        with self._run_lock:
            self.saver.restore(self.session, latest)
        return True

    def close(self) -> None:
        """
        Release the underlying TensorFlow session.
        """
        with self._run_lock:
            self.session.close()
