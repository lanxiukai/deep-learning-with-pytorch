"""Self-play policy/value prediction, legal distributions and position replay."""

import numpy as np
import torch
from torch import nn

from dl_utils.deep_rl.networks import mlp


class PolicyValueNetwork(nn.Module):
    def __init__(self, width=64):
        super().__init__()
        self.features = mlp(10, width, width)
        self.policy_head = nn.Linear(width, 9)
        self.value_head = nn.Linear(width, 1)

    def forward(self, observations):
        features = self.features(observations)
        return self.policy_head(features), self.value_head(features).tanh().squeeze(-1)


def legal_distribution(logits, legal):
    if logits.shape != legal.shape or not legal.any(dim=-1).all():
        raise ValueError("Each nonterminal policy row needs at least one legal action.")
    log_probabilities = logits.masked_fill(~legal, -torch.inf).log_softmax(dim=-1)
    probabilities = log_probabilities.exp()
    # The filler prevents 0*(-inf) in legal-target cross entropy; illegal mass stays zero.
    return probabilities, log_probabilities.masked_fill(~legal, 0)


class SelfPlayReplay:
    def __init__(self, capacity):
        self.capacity = capacity
        self.records = []

    def __len__(self):
        return len(self.records)

    def add_game(self, positions, outcome):
        if outcome not in (-1, 0, 1):
            raise ValueError(
                "Only a genuinely completed game's global outcome supplies labels."
            )
        for position, policy, visits in positions:
            legal = position.legal_mask()
            if (
                not np.isfinite(policy).all()
                or (policy < 0).any()
                or not np.isclose(policy.sum(), 1)
                or np.any(policy[~legal] != 0)
            ):
                raise ValueError(
                    "Search targets must be legal probability distributions."
                )
            self.records.append(
                {
                    "observations": position.encode(),
                    "legal": legal,
                    "policy": np.array(policy, copy=True),
                    "outcome": float(position.player * outcome),
                    "player": position.player,
                    "global_outcome": outcome,
                    "visits": np.array(visits, copy=True),
                }
            )
        self.records = self.records[-self.capacity :]

    def sample(self, batch_size, rng):
        indices = rng.integers(len(self.records), size=batch_size)
        return {
            name: torch.as_tensor(
                np.array([self.records[index][name] for index in indices]),
                dtype=torch.bool if name == "legal" else torch.float32,
            )
            for name in self.records[0]
        }

    def state_dict(self):
        return {"capacity": self.capacity, "records": self.records}

    def load_state_dict(self, state):
        if state["capacity"] != self.capacity:
            raise ValueError("Replay capacity must match the saved configuration.")
        self.records = state["records"]
