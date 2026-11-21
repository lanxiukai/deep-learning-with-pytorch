"""Uniform transition replay for DQN and Double DQN."""

import numpy as np
import torch


class ReplayBuffer:
    def __init__(self, capacity, observation_dim):
        self.capacity = capacity
        self.data = {
            "obs": np.zeros((capacity, observation_dim), dtype=np.float32),
            "actions": np.zeros(capacity, dtype=np.int64),
            "rewards": np.zeros((capacity, 1), dtype=np.float32),
            "next_obs": np.zeros((capacity, observation_dim), dtype=np.float32),
            "terminated": np.zeros((capacity, 1), dtype=np.float32),
            "truncated": np.zeros((capacity, 1), dtype=np.float32),
        }
        self.cursor, self.size = 0, 0

    def __len__(self):
        return self.size

    def add(self, obs, action, reward, next_obs, terminated, truncated):
        for name, value in zip(
            self.data, (obs, action, reward, next_obs, terminated, truncated)
        ):
            self.data[name][self.cursor] = value
        self.cursor = (self.cursor + 1) % self.capacity
        self.size = min(self.capacity, self.size + 1)

    def sample(self, batch_size, rng):
        indices = rng.integers(self.size, size=batch_size)
        return {
            name: torch.as_tensor(values[indices]) for name, values in self.data.items()
        }

    def state_dict(self):
        return {
            "capacity": self.capacity,
            "cursor": self.cursor,
            "size": self.size,
            "data": {
                name: values[: self.size].copy() for name, values in self.data.items()
            },
        }

    def load_state_dict(self, state):
        self.cursor, self.size = state["cursor"], state["size"]
        for name, values in state["data"].items():
            self.data[name][: self.size] = values
