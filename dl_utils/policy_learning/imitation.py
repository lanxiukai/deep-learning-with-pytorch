"""Expert-positive GAIL discrimination and its matching stable reward."""

import torch
from torch import nn
from torch.nn import functional as F

from dl_utils.deep_rl.networks import mlp


class Discriminator(nn.Module):
    def __init__(self, observation_dim, action_dim, hidden_dim=64):
        super().__init__()
        self.net = mlp(observation_dim + action_dim, 1, hidden_dim)

    def forward(self, normalized_observations, normalized_actions):
        return self.net(
            torch.cat((normalized_observations, normalized_actions), dim=-1)
        )


def discriminator_loss(expert_logits, policy_logits):
    return 0.5 * (
        F.binary_cross_entropy_with_logits(
            expert_logits, torch.ones_like(expert_logits)
        )
        + F.binary_cross_entropy_with_logits(
            policy_logits, torch.zeros_like(policy_logits)
        )
    )


def gail_reward(logits):
    return F.softplus(logits)  # -log(1 - sigmoid(logit)), with expert label one.
