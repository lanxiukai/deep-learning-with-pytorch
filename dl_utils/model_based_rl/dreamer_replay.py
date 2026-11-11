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
        if capacity < 1:
            raise ValueError("capacity must be positive.")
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
        required = {
            "observation",
            "previous_action",
            "reward",
            "is_first",
            "is_last",
            "is_terminal",
            "truncated",
        }
        if set(episode) != required:
            raise ValueError(
                "An episode must contain exactly the arrival-aligned replay fields."
            )
        length = len(episode["reward"])
        if (
            length < 2
            or episode["observation"].shape != (length, self.observation_dim)
            or episode["previous_action"].shape != (length, self.num_actions)
        ):
            raise ValueError(
                "An episode needs an initial observation and at least one real transition."
            )
        if any(
            episode[key].shape != (length,)
            for key in required - {"observation", "previous_action"}
        ):
            raise ValueError("Scalar replay fields must match the episode length.")
        first, last = episode["is_first"].astype(bool), episode["is_last"].astype(bool)
        terminal, truncated = (
            episode["is_terminal"].astype(bool),
            episode["truncated"].astype(bool),
        )
        if not first[0] or first[1:].any() or not last[-1] or last[:-1].any():
            raise ValueError(
                "Each stored episode must begin at a real reset and end at exactly one boundary."
            )
        if (terminal & truncated).any() or not np.array_equal(
            last, terminal | truncated
        ):
            raise ValueError(
                "Terminal and cutoff identities must remain separate and match the last flag."
            )
        if episode["reward"][0] != 0 or np.any(episode["previous_action"][0] != 0):
            raise ValueError("Reset reward and previous action must be zero.")
        if any(not np.isfinite(value).all() for value in episode.values()):
            raise ValueError("Replay fields must be finite.")
        if len(self.episodes) == self.capacity:
            removed = next(iter(self.episodes))
            del self.episodes[removed]
            self.online = deque(index for index in self.online if index != removed)
        self.episodes[self.next_id] = episode
        self.online.append(self.next_id)
        self.next_id += 1

    def sample(self, batch_size: int):
        if not self.episodes or batch_size < 1:
            raise ValueError("Sample a positive batch from nonempty replay.")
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
        if (state["observation_dim"], state["num_actions"], state["capacity"]) != (
            self.observation_dim,
            self.num_actions,
            self.capacity,
        ):
            raise ValueError("Replay shape/capacity must match the saved boundary.")
        state = copy.deepcopy(state)
        self.episodes = state["episodes"]
        self.online = deque(state["online"])
        self.next_id = state["next_id"]
        self.rng.bit_generator.state = state["rng"]
