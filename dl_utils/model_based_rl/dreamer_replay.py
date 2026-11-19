"""Whole-episode replay with a fresh online queue and true-reset inference."""

import copy
from collections import deque

import numpy as np
import torch


class EpisodeReplay:
    """Recompute current latents from each complete real episode's first state.

    Arrival-aligned fields include reset observation/reward=0/previous action=0.
    The final real successor is retained for both terminal and truncated ends.
    No sampling crosses episodes or starts halfway with an invented zero state.
    """

    def __init__(self, observation_dim: int, num_actions: int, capacity=1000, seed=0):
        self.observation_dim, self.num_actions, self.capacity = (
            observation_dim,
            num_actions,
            capacity,
        )
        self.episodes = {}
        self.online = deque()
        self.next_id = 0
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.episodes)

    def add(self, episode):
        episode = {key: np.asarray(value).copy() for key, value in episode.items()}
        if len(self.episodes) == self.capacity:
            removed = next(iter(self.episodes))
            del self.episodes[removed]
            self.online = deque(index for index in self.online if index != removed)
        self.episodes[self.next_id] = episode
        self.online.append(self.next_id)
        self.next_id += 1

    def sample(self, batch_size: int):
        indices = []
        while self.online and len(indices) < batch_size:
            indices.append(self.online.popleft())
        while len(indices) < batch_size:
            indices.append(int(self.rng.choice(list(self.episodes))))
        examples = [self.episodes[index] for index in indices]
        length = max(len(example["reward"]) for example in examples)
        batch = {}
        for key in examples[0]:
            sample = examples[0][key]
            values = np.zeros(
                (batch_size, length, *sample.shape[1:]), dtype=sample.dtype
            )
            for row, example in enumerate(examples):
                values[row, : len(example[key])] = example[key]
            batch[key] = torch.as_tensor(values)
        batch["valid"] = (
            torch.arange(length)[None]
            < torch.tensor([len(example["reward"]) for example in examples])[:, None]
        )
        batch["episode_id"] = torch.tensor(indices)
        return batch

    def state_dict(self):
        return copy.deepcopy(
            {
                "observation_dim": self.observation_dim,
                "num_actions": self.num_actions,
                "capacity": self.capacity,
                "episodes": self.episodes,
                "online": list(self.online),
                "next_id": self.next_id,
                "rng": self.rng.bit_generator.state,
            }
        )

    def load_state_dict(self, state):
        state = copy.deepcopy(state)
        self.episodes = state["episodes"]
        self.online = deque(state["online"])
        self.next_id = state["next_id"]
        self.rng.bit_generator.state = state["rng"]
