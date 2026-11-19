"""Complete synchronous joint episodes, padded only when batching."""

import numpy as np
import torch


class JointReplay:
    def __init__(self, capacity, horizon):
        self.capacity, self.horizon = capacity, horizon
        self.episodes = []

    def __len__(self):
        return len(self.episodes)

    def add(self, episode):
        self.episodes.append(
            {name: np.array(value, copy=True) for name, value in episode.items()}
        )
        self.episodes = self.episodes[-self.capacity :]

    def sample(self, batch_size, rng):
        indices = rng.integers(len(self.episodes), size=batch_size)
        batch = {}
        for name, first in self.episodes[0].items():
            values = np.zeros(
                (batch_size, self.horizon, *first.shape[1:]), dtype=first.dtype
            )
            for row, index in enumerate(indices):
                values[row, : len(self.episodes[index][name])] = self.episodes[index][
                    name
                ]
            dtype = (
                torch.bool
                if name in ("legal", "next_legal", "terminated", "truncated")
                else torch.long
                if name in ("actions", "episode_ids", "step_ids")
                else torch.float32
            )
            batch[name] = torch.as_tensor(values, dtype=dtype)
        filled = np.zeros((batch_size, self.horizon), dtype=bool)
        for row, index in enumerate(indices):
            filled[row, : len(self.episodes[index]["rewards"])] = True
        batch["filled"] = torch.as_tensor(filled)
        return batch

    def state_dict(self):
        return {
            "capacity": self.capacity,
            "horizon": self.horizon,
            "episodes": self.episodes,
        }

    def load_state_dict(self, state):
        self.episodes = state["episodes"]
