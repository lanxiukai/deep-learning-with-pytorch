"""Local-only utilities and state-conditioned nonnegative QMIX hypernetworks."""

import torch
from torch import nn
from torch.nn import functional as F

from dl_utils.deep_rl.networks import DiscreteQ, mlp


class AgentUtilities(nn.Module):
    def __init__(self, observation_dim, num_agents, num_actions, width):
        super().__init__()
        self.agents = nn.ModuleList(
            [DiscreteQ(observation_dim, num_actions, width) for _ in range(num_agents)]
        )

    def forward(self, local_observations):
        return torch.stack(
            [
                network(local_observations[..., agent, :])
                for agent, network in enumerate(self.agents)
            ],
            dim=-2,
        )


class VDNMixer(nn.Module):
    def forward(self, utilities, states):
        return utilities.sum(dim=-1)


class QMixer(nn.Module):
    def __init__(self, state_dim, num_agents, width):
        super().__init__()
        self.num_agents, self.width = num_agents, width
        self.first_weights = nn.Linear(state_dim, num_agents * width)
        self.first_bias = nn.Linear(state_dim, width)
        self.final_weights = nn.Linear(state_dim, width)
        self.final_bias = mlp(state_dim, 1, width)

    def forward(self, utilities, states):
        leading = utilities.shape[:-1]
        first = (
            self.first_weights(states)
            .abs()
            .reshape(*leading, self.num_agents, self.width)
        )
        hidden = F.elu(
            (utilities.unsqueeze(-2) @ first).squeeze(-2) + self.first_bias(states)
        )
        return (hidden * self.final_weights(states).abs()).sum(
            dim=-1
        ) + self.final_bias(states).squeeze(-1)
