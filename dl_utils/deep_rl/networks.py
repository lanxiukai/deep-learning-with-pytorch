"""Small control networks and correctly scaled bounded action distributions."""

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def mlp(input_dim, output_dim, hidden_dim=64):
    return nn.Sequential(
        nn.Linear(input_dim, hidden_dim),
        nn.Tanh(),
        nn.Linear(hidden_dim, hidden_dim),
        nn.Tanh(),
        nn.Linear(hidden_dim, output_dim),
    )


class DiscreteQ(nn.Module):
    def __init__(self, observation_dim, num_actions, hidden_dim=64, *, dueling=False):
        super().__init__()
        self.dueling = dueling
        self.features = nn.Sequential(
            nn.Linear(observation_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.advantage = nn.Linear(hidden_dim, num_actions)
        self.value = nn.Linear(hidden_dim, 1) if dueling else None

    def forward(self, observations):
        features = self.features(observations)
        advantage = self.advantage(features)
        if self.value is None:
            return advantage
        return self.value(features) + advantage - advantage.mean(dim=-1, keepdim=True)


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


class _BoundedActor(nn.Module):
    action_scale: torch.Tensor
    action_bias: torch.Tensor

    def __init__(self, action_low, action_high):
        super().__init__()
        low, high = (
            torch.as_tensor(action_low, dtype=torch.float32),
            torch.as_tensor(action_high, dtype=torch.float32),
        )
        if (
            low.ndim != 1
            or low.shape != high.shape
            or not torch.isfinite(low).all()
            or not torch.isfinite(high).all()
            or not torch.all(high > low)
        ):
            raise ValueError(
                "Action bounds must be finite, one-dimensional and ordered."
            )
        self.register_buffer("action_scale", (high - low) / 2)
        self.register_buffer("action_bias", (high + low) / 2)
        self.action_dim = low.numel()


class DeterministicActor(_BoundedActor):
    def __init__(self, observation_dim, action_low, action_high, hidden_dim=64):
        super().__init__(action_low, action_high)
        self.net = mlp(observation_dim, self.action_dim, hidden_dim)

    def forward(self, observations):
        return self.action_bias + self.action_scale * self.net(observations).tanh()


class SquashedGaussianActor(_BoundedActor):
    """Joint environment-unit density, including tanh and affine Jacobians.

    sample(obs) returns action [...,A] and joint log density [...,1]. Optional
    generators control Gaussian noise; samples are reparameterized. log_prob
    clamps inverse-tanh inputs at numerical endpoints, explicitly approximating
    actions stored exactly at a clipping boundary.
    """

    def __init__(
        self,
        observation_dim,
        action_low,
        action_high,
        hidden_dim=64,
        log_std_bounds=(-5.0, 2.0),
    ):
        super().__init__(action_low, action_high)
        self.net = mlp(observation_dim, 2 * self.action_dim, hidden_dim)
        self.log_std_bounds = log_std_bounds

    def forward(self, observations):
        mean, log_std = self.net(observations).chunk(2, dim=-1)
        return mean, log_std.clamp(*self.log_std_bounds)

    def _log_prob(self, mean, log_std, latent):
        gaussian = -0.5 * (
            ((latent - mean) / log_std.exp()) ** 2 + 2 * log_std + math.log(2 * math.pi)
        )
        log_tanh_jacobian = 2 * (math.log(2) - latent - F.softplus(-2 * latent))
        return (gaussian - log_tanh_jacobian - self.action_scale.log()).sum(
            dim=-1, keepdim=True
        )

    def sample(self, observations, *, deterministic=False, generator=None):
        mean, log_std = self(observations)
        latent = (
            mean
            if deterministic
            else mean
            + log_std.exp()
            * torch.randn(
                mean.shape, dtype=mean.dtype, device=mean.device, generator=generator
            )
        )
        action = self.action_bias + self.action_scale * latent.tanh()
        return action, self._log_prob(mean, log_std, latent)

    def log_prob(self, observations, actions):
        mean, log_std = self(observations)
        normalized = ((actions - self.action_bias) / self.action_scale).clamp(
            -1 + 1e-6, 1 - 1e-6
        )
        return self._log_prob(mean, log_std, torch.atanh(normalized))


class QNetwork(nn.Module):
    def __init__(self, observation_dim, action_dim, hidden_dim=64):
        super().__init__()
        self.net = mlp(observation_dim + action_dim, 1, hidden_dim)

    def forward(self, observations, actions):
        return self.net(torch.cat((observations, actions), dim=-1))


class TwinQ(nn.Module):
    def __init__(self, observation_dim, action_dim, hidden_dim=64):
        super().__init__()
        self.q1 = QNetwork(observation_dim, action_dim, hidden_dim)
        self.q2 = QNetwork(observation_dim, action_dim, hidden_dim)

    def forward(self, observations, actions):
        return self.q1(observations, actions), self.q2(observations, actions)


class EntropyTemperature(nn.Module):
    def __init__(self, initial_alpha=0.2):
        super().__init__()
        if not np.isfinite(initial_alpha) or initial_alpha <= 0:
            raise ValueError("initial_alpha must be positive.")
        self.log_alpha = nn.Parameter(
            torch.tensor(math.log(initial_alpha), dtype=torch.float32)
        )

    def forward(self):
        return self.log_alpha.exp()
