"""Uniform transition replay, episode fragments, and frozen-policy rollout sampling."""

import numpy as np
import torch


class ReplayBuffer:
    """Uniformly sample transitions from a fixed-capacity circular buffer."""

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


@torch.no_grad()
def collect_fragment(env, observation, actor, max_steps):
    """Collect under one actor snapshot and keep the actual pre-reset successor."""
    states, actions, rewards = [], [], []
    while True:
        distribution = actor.distribution(torch.as_tensor(observation)[None])
        action = int(distribution.sample().item())
        states.append(observation.copy())
        actions.append(action)
        observation, reward, terminated, truncated, _ = env.step(action)
        rewards.append(reward)
        if terminated or truncated or len(actions) == max_steps:
            return states, actions, rewards, observation, terminated, truncated


@torch.no_grad()
def collect_ppo_rollout(
    env,
    observation,
    factory,
    actor,
    value,
    counters,
    *,
    seed,
    rollout_steps,
    reset_at_end,
):
    """Record behavior-policy predictions before any minibatch updates."""
    transitions = []
    for collection_step in range(rollout_steps):
        tensor_obs = torch.as_tensor(observation)[None]
        distribution = actor.distribution(tensor_obs)
        sampled = distribution.sample()
        action = int(sampled.item())
        log_prob = float(distribution.log_prob(sampled).item())
        old_value = float(value(tensor_obs).item())
        next_obs, reward, terminated, environment_truncated, _ = env.step(action)
        reset_boundary = reset_at_end and collection_step == rollout_steps - 1
        collector_cutoff = reset_boundary and not (terminated or environment_truncated)
        truncated = environment_truncated or collector_cutoff
        counters["collector_cutoffs"] += int(collector_cutoff)
        next_value = float(value(torch.as_tensor(next_obs)[None]).item())
        transitions.append(
            {
                "obs": observation.copy(),
                "actions": action,
                "next_obs": next_obs.copy(),
                "rewards": reward,
                "terminated": terminated,
                "truncated": truncated,
                "old_log_prob": log_prob,
                "old_value": old_value,
                "next_value": next_value,
                "environment_truncated": environment_truncated,
                "collector_cutoff": collector_cutoff,
            }
        )
        counters["environment_steps"] += 1
        observation = next_obs
        if (terminated or truncated) and not reset_boundary:
            env = factory()
            observation = env.reset(seed * 100000 + counters["resets"])
            counters["resets"] += 1
    batch = {
        key: torch.as_tensor(
            np.asarray([step[key] for step in transitions]),
            dtype=torch.int64 if key == "actions" else torch.float32,
        )
        for key in transitions[0]
    }
    return env, observation, batch
