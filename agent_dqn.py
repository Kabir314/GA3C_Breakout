#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import queue
import threading
import time
from collections import deque
from typing import List, Tuple

import numpy as np

from agent import Agent
from dqn_model import DQN
from environment import Environment

np.random.seed(595)

# === GA3C hyperparameters (edit here) =======================================
MAX_TRAINING_EPISODES = 5000
TIME_MAX = 5
DISCOUNT_FACTOR = 0.99
LEARNING_RATE_START = 3e-4
LEARNING_RATE_END = 3e-4
ENTROPY_BETA_START = 0.01
ENTROPY_BETA_END = 0.01
ANNEALING_EPISODES = MAX_TRAINING_EPISODES
VALUE_LOSS_WEIGHT = 0.5
PREDICTOR_THREADS = 2
TRAINER_THREADS = 2
ACTOR_THREADS = 8
PREDICTION_BATCH_SIZE = 32
TRAINING_MIN_BATCH_SIZE = 32
PREDICTION_QUEUE_MAX = 256
TRAINING_QUEUE_MAX = 512
GRADIENT_CLIP_NORM = 40.0
RMSPROP_DECAY = 0.99
RMSPROP_MOMENTUM = 0.0
RMSPROP_EPSILON = 0.1
SAVE_MODEL_EVERY_EPISODES = 100
LOG_INTERVAL_EPISODES = 10
CHECKPOINT_DIR = "checkpoints_ga3c"
CLIP_REWARD = True
REWARD_CLIP_MIN = -1.0
REWARD_CLIP_MAX = 1.0
# ============================================================================


class _PredictionJob:
    __slots__ = ("state", "response")

    def __init__(self, state: np.ndarray, response: queue.Queue) -> None:
        self.state = state
        self.response = response


class _TrainingItem:
    __slots__ = ("states", "returns", "actions")

    def __init__(self, states: np.ndarray, returns: np.ndarray, actions: np.ndarray) -> None:
        self.states = states
        self.returns = returns
        self.actions = actions


class _PredictionWorker(threading.Thread):
    def __init__(self, agent: "Agent_DQN", worker_id: int) -> None:
        super().__init__(daemon=True)
        self.agent = agent
        self.worker_id = worker_id

    def run(self) -> None:
        q_pred = self.agent.prediction_queue
        while not self.agent.stop_event.is_set() or not q_pred.empty():
            try:
                job = q_pred.get(timeout=0.1)
            except queue.Empty:
                continue

            batch: List[_PredictionJob] = [job]
            while len(batch) < PREDICTION_BATCH_SIZE:
                try:
                    batch.append(q_pred.get_nowait())
                except queue.Empty:
                    break

            states = np.stack([item.state for item in batch], axis=0)
            policies, values = self.agent.model.predict(states)
            for idx, item in enumerate(batch):
                item.response.put((policies[idx], values[idx]))
                q_pred.task_done()


class _TrainerWorker(threading.Thread):
    def __init__(self, agent: "Agent_DQN", worker_id: int) -> None:
        super().__init__(daemon=True)
        self.agent = agent
        self.worker_id = worker_id

    def run(self) -> None:
        q_train = self.agent.training_queue
        while not self.agent.stop_event.is_set() or not q_train.empty():
            try:
                item = q_train.get(timeout=0.1)
            except queue.Empty:
                continue

            consumed: List[_TrainingItem] = [item]
            states_list = [item.states]
            returns_list = [item.returns]
            actions_list = [item.actions]
            batch_size = item.states.shape[0]

            while batch_size < TRAINING_MIN_BATCH_SIZE:
                try:
                    extra = q_train.get_nowait()
                except queue.Empty:
                    break
                consumed.append(extra)
                states_list.append(extra.states)
                returns_list.append(extra.returns)
                actions_list.append(extra.actions)
                batch_size += extra.states.shape[0]

            batch_states = np.concatenate(states_list, axis=0)
            batch_returns = np.concatenate(returns_list, axis=0)
            batch_actions = np.concatenate(actions_list, axis=0)

            lr = self.agent.current_learning_rate()
            beta = self.agent.current_entropy_beta()
            metrics = self.agent.model.train_batch(batch_states, batch_returns, batch_actions, lr, beta)
            self.agent.on_batch_trained(batch_size, metrics)

            for _ in consumed:
                q_train.task_done()


class _ActorWorker(threading.Thread):
    def __init__(self, agent: "Agent_DQN", worker_id: int) -> None:
        super().__init__(daemon=True)
        self.agent = agent
        self.worker_id = worker_id
        self.env = Environment(agent.env_name, agent.args, atari_wrapper=True, test=False)
        self.rng = np.random.RandomState(595 + worker_id * 997)

    def run(self) -> None:
        try:
            while not self.agent.stop_event.is_set():
                if self.agent.reached_episode_limit():
                    break

                state = self.env.reset()
                state_proc = self.agent.preprocess_state(state)
                buffer_states: List[np.ndarray] = []
                buffer_actions: List[int] = []
                buffer_rewards: List[float] = []
                episode_reward = 0.0

                done = False
                truncated = False
                while not done and not truncated and not self.agent.stop_event.is_set():
                    policy, _ = self.agent.request_prediction_processed(state_proc)
                    action = self._sample_action(policy)
                    next_state, reward, done, truncated, _ = self.env.step(action)
                    episode_reward += reward

                    clipped_reward = self._clip_reward(reward)
                    buffer_states.append(state_proc.copy())
                    buffer_actions.append(action)
                    buffer_rewards.append(clipped_reward)

                    next_state_proc = self.agent.preprocess_state(next_state)
                    should_flush = done or truncated or len(buffer_states) >= TIME_MAX
                    if should_flush:
                        bootstrap_value = 0.0
                        if not done and not truncated:
                            _, bootstrap_value = self.agent.request_prediction_processed(next_state_proc)
                        returns = self._compute_returns(buffer_rewards, bootstrap_value)
                        actions_one_hot = self.agent.encode_actions(buffer_actions)
                        self.agent.enqueue_training_batch(
                            np.stack(buffer_states, axis=0),
                            returns,
                            actions_one_hot,
                        )
                        buffer_states.clear()
                        buffer_actions.clear()
                        buffer_rewards.clear()

                    state_proc = next_state_proc

                episode_idx = self.agent.record_episode(episode_reward)
                if episode_idx >= MAX_TRAINING_EPISODES:
                    break
        finally:
            self.env.close()

    def _clip_reward(self, reward: float) -> float:
        if not CLIP_REWARD:
            return float(reward)
        return float(np.clip(reward, REWARD_CLIP_MIN, REWARD_CLIP_MAX))

    def _sample_action(self, policy: np.ndarray) -> int:
        probs = np.asarray(policy, dtype=np.float32)
        probs = np.clip(probs, 1e-6, 1.0)
        probs /= np.sum(probs)
        return int(self.rng.choice(len(probs), p=probs))

    def _compute_returns(self, rewards: List[float], bootstrap: float) -> np.ndarray:
        R = float(bootstrap)
        returns = np.zeros(len(rewards), dtype=np.float32)
        for idx in reversed(range(len(rewards))):
            R = rewards[idx] + DISCOUNT_FACTOR * R
            returns[idx] = R
        return returns


class Agent_DQN(Agent):
    def __init__(self, env, args):
        super().__init__(env)
        self.args = args
        self.env_name = getattr(args, "env_name", None) or "BreakoutNoFrameskip-v4"
        self.num_actions = self.env.get_action_space().n

        self.model = DQN(
            num_actions=self.num_actions,
            input_shape=(84, 84, 4),
            learning_rate=LEARNING_RATE_START,
            entropy_beta=ENTROPY_BETA_START,
            value_loss_weight=VALUE_LOSS_WEIGHT,
            grad_clip_norm=GRADIENT_CLIP_NORM,
            rmsprop_decay=RMSPROP_DECAY,
            rmsprop_momentum=RMSPROP_MOMENTUM,
            rmsprop_epsilon=RMSPROP_EPSILON,
            checkpoint_dir=CHECKPOINT_DIR,
        )

        self.prediction_queue: "queue.Queue[_PredictionJob]" = queue.Queue(maxsize=PREDICTION_QUEUE_MAX)
        self.training_queue: "queue.Queue[_TrainingItem]" = queue.Queue(maxsize=TRAINING_QUEUE_MAX)
        self.stop_event = threading.Event()

        self.prediction_threads: List[_PredictionWorker] = []
        self.trainer_threads: List[_TrainerWorker] = []
        self.actor_threads: List[_ActorWorker] = []

        self.global_episode = 0
        self.global_frames = 0
        self.episode_lock = threading.Lock()
        self.frame_lock = threading.Lock()

        self.recent_rewards: deque = deque(maxlen=100)
        self.last_total_loss = 0.0
        self.last_value_loss = 0.0
        self.last_policy_loss = 0.0
        self.last_entropy = 0.0

        if getattr(args, "test_dqn", False) or getattr(args, "train_dqn_again", False):
            print("loading trained model")
            if not self.model.load_latest():
                print("No checkpoint found. Starting from scratch.")

    # ------------------------------------------------------------------ Helpers
    @staticmethod
    def preprocess_state(state: np.ndarray) -> np.ndarray:
        return state.astype(np.float32) / 255.0

    def encode_actions(self, actions: List[int]) -> np.ndarray:
        one_hot = np.zeros((len(actions), self.num_actions), dtype=np.float32)
        one_hot[np.arange(len(actions)), actions] = 1.0
        return one_hot

    def enqueue_training_batch(self, states: np.ndarray, returns: np.ndarray, actions: np.ndarray) -> None:
        item = _TrainingItem(states.astype(np.float32), returns.astype(np.float32), actions.astype(np.float32))
        while not self.stop_event.is_set():
            try:
                self.training_queue.put(item, timeout=0.1)
                return
            except queue.Full:
                continue

    def request_prediction_processed(self, processed_state: np.ndarray) -> Tuple[np.ndarray, float]:
        if not self.prediction_threads:
            policy, value = self.model.predict(processed_state[np.newaxis, ...])
            return policy[0], float(value[0])

        response = queue.Queue(maxsize=1)
        job = _PredictionJob(processed_state, response)
        while not self.stop_event.is_set():
            try:
                self.prediction_queue.put(job, timeout=0.1)
                break
            except queue.Full:
                continue
        policy, value = response.get()
        return policy, float(value)

    def current_learning_rate(self) -> float:
        with self.episode_lock:
            episode = min(self.global_episode, max(ANNEALING_EPISODES - 1, 1))
        frac = episode / max(ANNEALING_EPISODES - 1, 1)
        return LEARNING_RATE_START + frac * (LEARNING_RATE_END - LEARNING_RATE_START)

    def current_entropy_beta(self) -> float:
        with self.episode_lock:
            episode = min(self.global_episode, max(ANNEALING_EPISODES - 1, 1))
        frac = episode / max(ANNEALING_EPISODES - 1, 1)
        return ENTROPY_BETA_START + frac * (ENTROPY_BETA_END - ENTROPY_BETA_START)

    def on_batch_trained(self, batch_size: int, metrics: Tuple[float, float, float, float]) -> None:
        total_loss, policy_loss, value_loss, entropy = metrics
        with self.frame_lock:
            self.global_frames += batch_size
            self.last_total_loss = total_loss
            self.last_policy_loss = policy_loss
            self.last_value_loss = value_loss
            self.last_entropy = entropy

    def record_episode(self, reward: float) -> int:
        with self.episode_lock:
            self.recent_rewards.append(reward)
            self.global_episode += 1
            episode_idx = self.global_episode
            if episode_idx % SAVE_MODEL_EVERY_EPISODES == 0:
                self.model.save(episode_idx)
            if episode_idx >= MAX_TRAINING_EPISODES:
                self.stop_event.set()
        return episode_idx

    def reached_episode_limit(self) -> bool:
        with self.episode_lock:
            return self.global_episode >= MAX_TRAINING_EPISODES

    # ------------------------------------------------------------------ API
    def init_game_setting(self):
        pass

    def make_action(self, observation, test=True):
        state_proc = self.preprocess_state(np.asarray(observation))
        policy, _ = self.model.predict(state_proc[np.newaxis, ...])
        policy = policy[0]
        if test:
            action = int(np.argmax(policy))
        else:
            policy = np.clip(policy, 1e-6, 1.0)
            policy /= np.sum(policy)
            action = int(np.random.choice(self.num_actions, p=policy))
        return action

    def train(self):
        if getattr(self.args, "test_dqn", False):
            print("Test mode active. Skipping training.")
            return

        self.stop_event.clear()
        self.prediction_threads = [_PredictionWorker(self, i) for i in range(PREDICTOR_THREADS)]
        self.trainer_threads = [_TrainerWorker(self, i) for i in range(TRAINER_THREADS)]
        self.actor_threads = [_ActorWorker(self, i) for i in range(ACTOR_THREADS)]

        for thread in self.prediction_threads + self.trainer_threads + self.actor_threads:
            thread.start()

        last_logged_episode = 0
        try:
            while not self.stop_event.is_set():
                time.sleep(1.0)
                if self.reached_episode_limit() and self.training_queue.empty():
                    break

                with self.episode_lock:
                    episodes_done = self.global_episode
                    rewards_snapshot = list(self.recent_rewards)

                if episodes_done - last_logged_episode >= LOG_INTERVAL_EPISODES:
                    avg_reward = float(np.mean(rewards_snapshot)) if rewards_snapshot else 0.0
                    print(
                        "[GA3C] episodes=%d avg_reward=%.2f "
                        "loss=%.4f (policy=%.4f value=%.4f ent=%.4f) "
                        "queues(train=%d, predict=%d) lr=%.6f beta=%.4f"
                        % (
                            episodes_done,
                            avg_reward,
                            self.last_total_loss,
                            self.last_policy_loss,
                            self.last_value_loss,
                            self.last_entropy,
                            self.training_queue.qsize(),
                            self.prediction_queue.qsize(),
                            self.current_learning_rate(),
                            self.current_entropy_beta(),
                        )
                    )
                    last_logged_episode = episodes_done
        except KeyboardInterrupt:
            print("KeyboardInterrupt received: stopping training...")
            self.stop_event.set()
        finally:
            self.stop_event.set()
            for actor in self.actor_threads:
                actor.join()

            while not self.training_queue.empty():
                try:
                    leftover = self.training_queue.get_nowait()
                    self.training_queue.task_done()
                except queue.Empty:
                    break

            for trainer in self.trainer_threads:
                trainer.join()

            while not self.prediction_queue.empty():
                try:
                    leftover = self.prediction_queue.get_nowait()
                    self.prediction_queue.task_done()
                except queue.Empty:
                    break

            for predictor in self.prediction_threads:
                predictor.join()

            with self.episode_lock:
                final_episode = self.global_episode
            self.model.save(final_episode)
