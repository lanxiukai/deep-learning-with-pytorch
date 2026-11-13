"""Joint policy/value prediction and exact legal-action distributions."""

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
