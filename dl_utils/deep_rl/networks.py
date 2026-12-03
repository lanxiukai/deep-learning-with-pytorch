"""Scalar action values, a categorical actor and a state-value critic."""

import torch
from torch import nn


def mlp(input_dim, output_dim, hidden_dim=64, *, bias=True):
    return nn.Sequential(
        nn.Linear(input_dim, hidden_dim, bias=bias),
        nn.Tanh(),
        nn.Linear(hidden_dim, hidden_dim, bias=bias),
        nn.Tanh(),
        nn.Linear(hidden_dim, output_dim, bias=bias),
    )


class DiscreteQ(nn.Module):
    def __init__(self, observation_dim, num_actions, hidden_dim=64):
        super().__init__()
        # B = batch size, D = observation_dim, H = hidden_dim, A = num_actions.
        self.net = nn.Sequential(
            nn.Linear(observation_dim, hidden_dim),  # (B, D) -> (B, H)
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),  # (B, H) -> (B, H)
            nn.ReLU(),
            nn.Linear(hidden_dim, num_actions),  # (B, H) -> (B, A)
        )

    def forward(self, observations):
        # observations (B, D), e.g. (1, 4) for one CartPole-v1 observation.
        # CartPole-v1 row [cart position, cart velocity,
        # pole angle, pole angular velocity].
        # Q values (B, A), CartPole-v1 (B, 2) with columns [push left, push right].
        return self.net(observations)


class CategoricalActor(nn.Module):
    def __init__(
        self,
        observation_dim,
        num_actions,
        hidden_dim=64,
        *,
        bias=True,
        input_scale=None,
    ):
        super().__init__()
        self.net = mlp(observation_dim, num_actions, hidden_dim, bias=bias)
        if input_scale is not None:
            input_scale = torch.as_tensor(input_scale, dtype=torch.float32)
        self.register_buffer("input_scale", input_scale)

    def forward(self, observations):
        if self.input_scale is not None:
            observations = observations * self.input_scale
        return self.net(observations)

    def distribution(self, observations):
        return torch.distributions.Categorical(logits=self(observations))


class ValueNetwork(nn.Module):
    def __init__(self, observation_dim, hidden_dim=64):
        super().__init__()
        self.net = mlp(observation_dim, 1, hidden_dim)

    def forward(self, observations):
        return self.net(observations)
