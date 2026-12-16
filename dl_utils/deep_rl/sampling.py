"""Uniform transition replay, episode fragments, and frozen-policy rollout sampling."""

import numpy as np
import torch
from tqdm import trange


class ReplayBuffer:
    """Uniformly sample transitions from a fixed-capacity circular buffer."""

    def __init__(self, capacity, observation_dim, *, action_dim=None):
        self.capacity = capacity
        # Discrete action indices (C,) or continuous action vectors (C, A).
        if action_dim is None:
            actions = np.zeros(capacity, dtype=np.int64)
        else:
            actions = np.zeros((capacity, action_dim), dtype=np.float32)
        # C = capacity, D = observation_dim. One transition per shared slot index.
        self.data = {
            # Observation before the action (C, D)
            "obs": np.zeros((capacity, observation_dim), dtype=np.float32),
            "actions": actions,
            # Immediate reward R_{t+1} (C, 1)
            "rewards": np.zeros((capacity, 1), dtype=np.float32),
            # Observation after the action, before any reset (C, D)
            "next_obs": np.zeros((capacity, observation_dim), dtype=np.float32),
            # Only MDP termination masks the bootstrap (C, 1).
            "terminated": np.zeros((capacity, 1), dtype=np.float32),
        }
        # cursor = next write slot across episodes.
        # size = number of currently stored transitions available to sample.
        self.cursor, self.size = 0, 0

    def __len__(self):
        return self.size

    def add(self, obs, action, reward, next_obs, terminated):
        # Pair the arguments with field names in dictionary insertion order.
        for name, value in zip(
            self.data, (obs, action, reward, next_obs, terminated), strict=True
        ):
            self.data[name][self.cursor] = value
        # After N writes from empty, cursor = N % C and size = min(N, C).
        # Once full, each write replaces the oldest transition.
        self.cursor = (self.cursor + 1) % self.capacity
        self.size = min(self.capacity, self.size + 1)

    def sample(self, batch_size, rng):
        # Stored terminal and truncated transitions are eligible for sampling.
        # B = batch_size. iid uniform indices from [0, self.size).
        indices = rng.integers(self.size, size=batch_size)  # (B,)
        # Shared indices keep fields aligned. obs/next_obs (B, D), actions (B,) or (B, A),
        # rewards/terminated (B, 1).
        return {
            name: torch.as_tensor(values[indices]) for name, values in self.data.items()
        }


def sample_uniform_action(env, rng):
    return rng.uniform(env.action_low, env.action_high).astype(np.float32)


def collect_real_steps(env, observation, action_fn, replay, steps, reset_seeds):
    """Append actual transitions and return the observation for the next decision."""
    for _ in range(steps):
        action = action_fn(observation)
        next_obs, reward, terminated, truncated, _ = env.step(action)
        replay.add(observation, action, reward, next_obs, terminated)
        observation = (
            env.reset(next(reset_seeds)) if terminated or truncated else next_obs
        )
    return observation


def train_with_replay(
    env, agent, *, seed, steps, batch_size, replay_capacity, action_fn, on_step=None
):
    """Train a continuous-action agent on a fresh buffer of executed transitions."""
    # C = replay_capacity, B = batch_size, D = observation_dim, A = action_dim.
    # Keep one circular buffer of capacity C across all training episodes.
    replay = ReplayBuffer(
        replay_capacity, env.observation_dim, action_dim=len(env.action_low)
    )
    # Separate replay RNG and a reproducible reset seed sequence.
    replay_rng = np.random.default_rng(seed + 2000)
    episode_seed = seed * 10000
    obs = env.reset(episode_seed)  # (D,)
    # steps counts real environment transitions across episodes.
    for step in trange(1, steps + 1, desc=type(agent).__name__, unit="step"):
        action = action_fn(obs)  # (A,) continuous action vector
        next_obs, reward, terminated, truncated, _ = env.step(action)
        # Store next_obs (D,) before any reset, with the terminal flag.
        replay.add(obs, action, reward, next_obs, terminated)
        # One update per step once the buffer holds at least B transitions.
        if len(replay) >= batch_size:
            # obs/next_obs (B, D), actions (B, A), rewards/terminated (B, 1).
            agent.update(replay.sample(batch_size, replay_rng))
        obs = next_obs
        # Either episode-ending flag starts a new episode if training continues.
        if (terminated or truncated) and step < steps:
            episode_seed += 1
            obs = env.reset(episode_seed)
        # Run the callback after this step's update and any environment reset.
        if on_step is not None:
            on_step(step)
    return agent.actor  # Final online policy network.


@torch.no_grad()
def collect_fragment(env, observation, actor, max_steps):
    """Collect a fragment with the current discrete policy.

    With max_steps=None, collect until the environment ends the episode.
    """
    # D = observation_dim. The three lists hold one entry per transition.
    states, actions, rewards = [], [], []
    while True:
        # Current observation (D,) -> actor input (1, D).
        distribution = actor.distribution(torch.as_tensor(observation)[None])
        action = int(distribution.sample().item())  # One sampled index as a Python int.
        # Copy S_t in case the environment reuses the observation array.
        states.append(observation.copy())  # states[t] = S_t (D,)
        actions.append(action)  # actions[t] = A_t
        observation, reward, terminated, truncated, _ = env.step(action)
        rewards.append(reward)  # rewards[t] = R_{t+1}, observation = S_{t+1}
        # Reaching max_steps can end the fragment before the episode ends.
        if terminated or truncated or len(actions) == max_steps:
            # T entries per list, final observation S_T (D,) and last-step flags.
            return states, actions, rewards, observation, terminated, truncated


@torch.no_grad()
def collect_policy_rollout(env, observation, actor, value, reset_seeds, rollout_steps):
    """Keep the environment across rollouts, resetting only at episode boundaries."""
    critic = value
    transitions = []
    for _ in range(rollout_steps):
        tensor_obs = torch.as_tensor(observation)[None]
        distribution = actor.distribution(tensor_obs)
        sampled = distribution.sample()
        action = int(sampled.item())
        next_obs, reward, terminated, truncated, _ = env.step(action)
        transitions.append(
            {
                "obs": observation,
                "actions": action,
                "rewards": reward,
                "terminated": terminated,
                "truncated": truncated,
                "old_log_prob": distribution.log_prob(sampled).item(),
                "old_value": critic(tensor_obs).item(),
                "next_value": critic(torch.as_tensor(next_obs)[None]).item(),
            }
        )
        observation = (
            env.reset(next(reset_seeds)) if terminated or truncated else next_obs
        )
    batch = {
        key: torch.as_tensor(
            np.asarray([step[key] for step in transitions]),
            dtype=torch.int64 if key == "actions" else torch.float32,
        )
        for key in transitions[0]
    }
    return observation, batch
