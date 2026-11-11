"""Transition replay with optional proportional PER and explicit shapes."""

import numpy as np
import torch


class ReplayBuffer:
    def __init__(
        self,
        capacity,
        observation_dim,
        action_dim=1,
        *,
        discrete=False,
        prioritized=False,
        alpha=0.6,
        priority_epsilon=1e-6,
    ):
        if (
            capacity < 1
            or observation_dim < 1
            or action_dim < 1
            or not 0 <= alpha <= 1
            or priority_epsilon <= 0
        ):
            raise ValueError("Invalid replay dimensions or priority configuration.")
        self.capacity, self.observation_dim, self.action_dim = (
            capacity,
            observation_dim,
            action_dim,
        )
        self.discrete, self.prioritized = discrete, prioritized
        self.alpha, self.priority_epsilon = alpha, priority_epsilon
        action_shape = () if discrete else (action_dim,)
        self.data = {
            "obs": np.zeros((capacity, observation_dim), dtype=np.float32),
            "actions": np.zeros(
                (capacity, *action_shape), dtype=np.int64 if discrete else np.float32
            ),
            "rewards": np.zeros((capacity, 1), dtype=np.float32),
            "next_obs": np.zeros((capacity, observation_dim), dtype=np.float32),
            "terminated": np.zeros((capacity, 1), dtype=np.float32),
            "truncated": np.zeros((capacity, 1), dtype=np.float32),
        }
        self.priorities = np.ones(capacity, dtype=np.float64)
        self.cursor, self.size = 0, 0

    def __len__(self):
        return self.size

    def add(self, obs, action, reward, next_obs, terminated, truncated):
        obs, next_obs = np.asarray(obs), np.asarray(next_obs)
        action = np.asarray(action)
        if (
            obs.shape != (self.observation_dim,)
            or next_obs.shape != obs.shape
            or action.shape != (() if self.discrete else (self.action_dim,))
            or not np.isfinite(obs).all()
            or not np.isfinite(next_obs).all()
            or not np.isfinite(action).all()
            or not np.isfinite(reward)
        ):
            raise ValueError("Invalid transition shape or non-finite value.")
        if self.discrete and (action.dtype.kind not in "iu" or action.item() < 0):
            raise ValueError("Discrete actions must be nonnegative integer indices.")
        priority = float(self.priorities[: self.size].max()) if self.size else 1.0
        for name, value in zip(
            self.data, (obs, action, reward, next_obs, terminated, truncated)
        ):
            self.data[name][self.cursor] = value
        self.priorities[self.cursor] = priority
        self.cursor = (self.cursor + 1) % self.capacity
        self.size = min(self.capacity, self.size + 1)

    def sample(self, batch_size, rng, *, beta=0.4, device="cpu"):
        if self.size < 1 or batch_size < 1 or not 0 <= beta <= 1:
            raise ValueError("Replay must be nonempty and sampling parameters valid.")
        probabilities = (
            self.priorities[: self.size] ** self.alpha
            if self.prioritized
            else np.ones(self.size)
        )
        probabilities /= probabilities.sum()
        indices = rng.choice(self.size, size=batch_size, replace=True, p=probabilities)
        weights = (self.size * probabilities[indices]) ** (-beta)
        # Normalize by the maximum over the entire buffer, not this random batch.
        weights /= (self.size * probabilities.min()) ** (-beta)
        batch = {
            name: torch.as_tensor(values[indices], device=device)
            for name, values in self.data.items()
        }
        batch.update(
            indices=indices,
            probabilities=probabilities[indices].copy(),
            weights=torch.as_tensor(
                weights[:, None], dtype=torch.float32, device=device
            ),
        )
        return batch

    def update_priorities(self, indices, td_errors):
        errors = np.asarray(td_errors, dtype=float).reshape(-1)
        indices = np.asarray(indices)
        if (
            indices.shape != errors.shape
            or np.any(indices < 0)
            or np.any(indices >= self.size)
            or not np.isfinite(errors).all()
        ):
            raise ValueError("Priority updates must match finite sampled errors.")
        self.priorities[indices] = np.abs(errors) + self.priority_epsilon

    def state_dict(self):
        return {
            "capacity": self.capacity,
            "observation_dim": self.observation_dim,
            "action_dim": self.action_dim,
            "discrete": self.discrete,
            "prioritized": self.prioritized,
            "alpha": self.alpha,
            "priority_epsilon": self.priority_epsilon,
            "cursor": self.cursor,
            "size": self.size,
            "data": {
                name: values[: self.size].copy() for name, values in self.data.items()
            },
            "priorities": self.priorities[: self.size].copy(),
        }

    def load_state_dict(self, state):
        for key in (
            "capacity",
            "observation_dim",
            "action_dim",
            "discrete",
            "prioritized",
            "alpha",
            "priority_epsilon",
        ):
            if getattr(self, key) != state[key]:
                raise ValueError(f"Replay configuration mismatch: {key}")
        self.cursor, self.size = state["cursor"], state["size"]
        for name, values in state["data"].items():
            self.data[name][: self.size] = values
        self.priorities[: self.size] = state["priorities"]
