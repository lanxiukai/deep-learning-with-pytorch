"""Scalar action values, a categorical actor and a state-value critic."""

import torch
from torch import nn


def mlp(input_dim, output_dim, hidden_dim=64):
    return nn.Sequential(
        nn.Linear(input_dim, hidden_dim),
        nn.Tanh(),
        nn.Linear(hidden_dim, hidden_dim),
        nn.Tanh(),
        nn.Linear(hidden_dim, output_dim),
    )


class DiscreteQ(nn.Module):
    def __init__(self, observation_dim, num_actions, hidden_dim=64):
        super().__init__()
        self.features = nn.Sequential(
            nn.Linear(observation_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        # Saved DQN checkpoints call this action-value head "advantage".
        self.advantage = nn.Linear(hidden_dim, num_actions)

    def forward(self, observations):
        return self.advantage(self.features(observations))


class CategoricalActor(nn.Module):
    def __init__(self, observation_dim, num_actions, hidden_dim=64):
        super().__init__()
        self.net = mlp(observation_dim, num_actions, hidden_dim)

    def forward(self, observations):
        return self.net(observations)

    def distribution(self, observations):
        return torch.distributions.Categorical(logits=self(observations))


class ValueNetwork(nn.Module):
    def __init__(self, observation_dim, hidden_dim=64):
        super().__init__()
        self.net = mlp(observation_dim, 1, hidden_dim)

    def forward(self, observations):
        return self.net(observations)
