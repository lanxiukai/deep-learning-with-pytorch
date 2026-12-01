"""Uniform transition replay, episode fragments, and frozen-policy rollout sampling."""

import numpy as np
import torch


class ReplayBuffer:
    """Uniformly sample transitions from a fixed-capacity circular buffer."""

    def __init__(self, capacity, observation_dim):
        self.capacity = capacity
        # C = capacity, D = observation_dim. One transition per shared slot index.
        self.data = {
            # Observation before the action (C, D)
            "obs": np.zeros((capacity, observation_dim), dtype=np.float32),
            # Executed action index (C,)
            "actions": np.zeros(capacity, dtype=np.int64),
            # Immediate reward R_{t+1} (C, 1)
            "rewards": np.zeros((capacity, 1), dtype=np.float32),
            # Observation after the action, before any reset (C, D)
            "next_obs": np.zeros((capacity, observation_dim), dtype=np.float32),
            # 0/1 MDP termination flag (C, 1)
            "terminated": np.zeros((capacity, 1), dtype=np.float32),
            # 0/1 time-limit or collection cutoff flag (C, 1)
            "truncated": np.zeros((capacity, 1), dtype=np.float32),
        }
        # cursor = next write slot across episodes.
        # size = number of currently stored transitions available to sample.
        self.cursor, self.size = 0, 0

    def __len__(self):
        return self.size

    def add(self, obs, action, reward, next_obs, terminated, truncated):
        # Pair the arguments with field names in dictionary insertion order.
        for name, value in zip(
            self.data, (obs, action, reward, next_obs, terminated, truncated)
        ):
            self.data[name][self.cursor] = value
        # After N writes from empty, cursor = N % C and size = min(N, C).
        # Once full, each write replaces the oldest transition.
        self.cursor = (self.cursor + 1) % self.capacity
        self.size = min(self.capacity, self.size + 1)

    def sample(self, batch_size, rng):
        # Stored terminal and truncated transitions are eligible for sampling.
        # B = batch_size. Draw B integers uniformly with replacement from
        # 0 through self.size - 1.
        indices = rng.integers(self.size, size=batch_size)  # (B,)
        # Shared indices keep fields aligned. obs/next_obs (B, D), actions (B,),
        # rewards/terminated/truncated (B, 1).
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
