"""Observation-only recurrent Q and whole-episode sequence replay primitives.

Historical pinned tutorial: 7.3g, (1.2), (2.1), (3.1)-(3.3), ai-notebooks
16ff2bc193f898af62d9cc438a9a2a17cc1bb4bc. The retained extension is map-only
in current 7.1 section6.1 at ai-notebooks@a9023af. Each model reconstructs its own
hidden/cell state from raw reset history. Full-episode
BPTT needs no midsequence burn-in and makes no cached-hidden approximation.
"""

import copy

import numpy as np
import torch
from torch import nn


class RecurrentQ(nn.Module):
    def __init__(self, observation_dim, num_actions, hidden_dim=64):
        super().__init__()
        self.observation_dim, self.num_actions, self.hidden_dim = (
            observation_dim,
            num_actions,
            hidden_dim,
        )
        self.encoder = nn.Sequential(nn.Linear(observation_dim, hidden_dim), nn.ReLU())
        self.cell = nn.LSTMCell(hidden_dim, hidden_dim)
        self.head = nn.Linear(hidden_dim, num_actions)

    def initial(self, batch_size):
        reference = self.head.weight
        zeros = reference.new_zeros(batch_size, self.hidden_dim)
        return zeros, zeros.clone()

    def step(self, observation, state, reset=None):
        if reset is not None:
            keep = (~reset.bool()).to(observation.dtype)[:, None]
            state = state[0] * keep, state[1] * keep
        state = self.cell(self.encoder(observation), state)
        return self.head(state[0]), state

    def forward(
        self, observations, is_first, valid_observations, *, reset_each_step=False
    ):
        state, values = self.initial(observations.shape[0]), []
        for time in range(observations.shape[1]):
            valid = valid_observations[:, time].bool()
            # Invalid padding is not an observation, even if it contains NaNs.
            observation = torch.where(
                valid[:, None],
                observations[:, time],
                torch.zeros_like(observations[:, time]),
            )
            reset = is_first[:, time].bool() | reset_each_step
            _, candidate = self.step(observation, state, reset)
            state = (
                torch.where(valid[:, None], candidate[0], state[0]),
                torch.where(valid[:, None], candidate[1], state[1]),
            )
            values.append(self.head(state[0]))
        return torch.stack(values, 1), state


class EpisodeSequenceReplay:
    def __init__(self, capacity_episodes, observation_dim, num_actions):
        self.capacity_episodes, self.observation_dim, self.num_actions = (
            capacity_episodes,
            observation_dim,
            num_actions,
        )
        self.episodes = []

    def __len__(self):
        return len(self.episodes)

    def add(self, observations, actions, rewards, terminated, truncated):
        arrays = {
            "observations": np.array(observations, dtype=np.float32, copy=True),
            "actions": np.array(actions, dtype=np.int64, copy=True),
            "rewards": np.array(rewards, dtype=np.float32, copy=True),
            "terminated": np.array(terminated, dtype=bool, copy=True),
            "truncated": np.array(truncated, dtype=bool, copy=True),
        }
        for value in arrays.values():
            value.setflags(write=False)
        self.episodes.append(arrays)
        if len(self.episodes) > self.capacity_episodes:
            self.episodes.pop(0)

    def sample(self, batch_episodes, rng):
        indices = rng.integers(len(self.episodes), size=batch_episodes)
        selected = [self.episodes[index] for index in indices]
        lengths = np.array([len(episode["actions"]) for episode in selected])
        maximum = int(lengths.max())
        batch = {
            "observations": torch.zeros(
                batch_episodes, maximum + 1, self.observation_dim
            ),
            "actions": torch.zeros(batch_episodes, maximum, dtype=torch.long),
            "rewards": torch.zeros(batch_episodes, maximum),
            "terminated": torch.zeros(batch_episodes, maximum, dtype=torch.bool),
            "truncated": torch.zeros(batch_episodes, maximum, dtype=torch.bool),
        }
        for row, episode in enumerate(selected):
            length = len(episode["actions"])
            for key in episode:
                count = length + 1 if key == "observations" else length
                batch[key][row, :count] = torch.as_tensor(episode[key].copy())
        batch["loss_mask"] = (
            torch.arange(maximum)[None] < torch.as_tensor(lengths)[:, None]
        )
        batch["observation_mask"] = (
            torch.arange(maximum + 1)[None] <= torch.as_tensor(lengths)[:, None]
        )
        batch["is_first"] = torch.zeros_like(batch["observation_mask"])
        batch["is_first"][:, 0] = True
        batch["episode_indices"] = torch.as_tensor(indices)
        return batch

    def state_dict(self):
        return copy.deepcopy(
            {
                "capacity_episodes": self.capacity_episodes,
                "observation_dim": self.observation_dim,
                "num_actions": self.num_actions,
                "episodes": self.episodes,
            }
        )

    def load_state_dict(self, state):
        self.episodes = copy.deepcopy(state["episodes"])
        for episode in self.episodes:
            for value in episode.values():
                value.setflags(write=False)


def required_observations(batch):
    """Retain real cutoff successors; skip unused post-terminal observations."""
    needed = batch["observation_mask"].clone()
    needed[:, 1:] &= ~batch["terminated"]
    return needed


@torch.no_grad()
def sequence_td_targets(next_values, rewards, terminated, loss_mask, gamma):
    targets = torch.zeros_like(rewards)
    targets[loss_mask] = rewards.detach()[loss_mask]
    live = loss_mask & ~terminated.bool()
    if live.any():
        targets[live] += gamma * next_values[live].max(-1).values
    return targets


def masked_td_loss(predictions, targets, loss_mask):
    return 0.5 * (predictions[loss_mask] - targets.detach()[loss_mask]).square().mean()
