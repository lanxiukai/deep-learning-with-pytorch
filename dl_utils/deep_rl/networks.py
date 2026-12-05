"""Policy and value networks for discrete and continuous control."""

import math
from copy import deepcopy

import torch
import torch.nn.functional as F
from numpy.typing import ArrayLike
from torch import nn

type ObservationScale = ArrayLike | torch.Tensor


def _hidden_layers(input_dim, hidden_dim, bias, activation):
    return (
        nn.Linear(input_dim, hidden_dim, bias=bias),
        activation(),
        nn.Linear(hidden_dim, hidden_dim, bias=bias),
        activation(),
    )


def mlp(
    input_dim,
    output_dim,
    hidden_dim=64,
    *,
    bias=True,
    activation: type[nn.Module] = nn.Tanh,
):
    return nn.Sequential(
        *_hidden_layers(input_dim, hidden_dim, bias, activation),
        nn.Linear(hidden_dim, output_dim, bias=bias),
    )


def make_target(model):
    """Start a frozen target network at the online parameters."""
    return deepcopy(model).requires_grad_(False).eval()


@torch.no_grad()
def polyak_update(online, target, tau):
    """Move each target parameter a fraction tau toward its online counterpart."""
    # Pair parameter tensors in order. strict=True requires equal counts.
    for source, dest in zip(online.parameters(), target.parameters(), strict=True):
        dest.lerp_(source, tau)  # In-place dest <- (1 - tau) * dest + tau * source.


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


def _action_bounds(action_low, action_high):
    low = torch.as_tensor(action_low, dtype=torch.float32)
    high = torch.as_tensor(action_high, dtype=torch.float32)
    if low.ndim != 1 or not low.numel() or low.shape != high.shape:
        raise ValueError("expected matching nonempty vectors of action bounds")
    if not torch.all(torch.isfinite(low) & torch.isfinite(high) & (low < high)):
        raise ValueError("each action needs finite, ordered bounds")
    return low, high


class DeterministicActor(nn.Module):
    """Map each state to a continuous action within per-component bounds."""

    action_low: torch.Tensor
    action_high: torch.Tensor

    def __init__(
        self,
        observation_dim,
        action_low,
        action_high,
        hidden_dim=64,
        *,
        bias=True,
        input_scale=1.0,
    ):
        super().__init__()
        low, high = _action_bounds(action_low, action_high)
        self.register_buffer("action_low", low)
        self.register_buffer("action_high", high)
        self.register_buffer(
            "input_scale", torch.as_tensor(input_scale, dtype=torch.float32)
        )
        self.net = mlp(observation_dim, len(low), hidden_dim, bias=bias)

    def forward(self, observations):
        unit_action = self.net(observations * self.input_scale).tanh()
        midpoint = (self.action_high + self.action_low) / 2
        half_range = (self.action_high - self.action_low) / 2
        return midpoint + half_range * unit_action

    @torch.no_grad()
    def act(self, observation):
        state = torch.as_tensor(
            observation, dtype=self.action_low.dtype, device=self.action_low.device
        )
        return self(state).cpu().numpy()


class SquashedGaussianActor(nn.Module):
    """Transform a diagonal Gaussian into a bounded continuous action policy."""

    action_low: torch.Tensor
    action_high: torch.Tensor
    action_center: torch.Tensor
    action_scale: torch.Tensor
    log_action_scale: torch.Tensor
    input_scale: torch.Tensor

    def __init__(
        self,
        observation_dim,
        action_low,
        action_high,
        hidden_dim=64,
        *,
        bias=True,
        input_scale: ObservationScale = 1.0,
    ):
        super().__init__()
        low, high = _action_bounds(action_low, action_high)
        center = (high.double() + low.double()) / 2
        scale = (high.double() - low.double()) / 2
        self.register_buffer("action_low", low.detach().clone())
        self.register_buffer("action_high", high.detach().clone())
        self.register_buffer("action_center", center.to(low).detach())
        self.register_buffer("action_scale", scale.to(low).detach())
        self.register_buffer("log_action_scale", scale.log().to(low).detach())
        self.register_buffer(
            "input_scale", torch.as_tensor(input_scale, dtype=torch.float32)
        )
        self.features = nn.Sequential(
            *_hidden_layers(observation_dim, hidden_dim, bias, nn.Tanh)
        )
        self.mean_head = nn.Linear(hidden_dim, len(low), bias=bias)
        self.log_std_head = nn.Linear(hidden_dim, len(low))

    def forward(self, observations):
        """Return the latent Gaussian mean and bounded per-component log scale."""
        features = self.features(observations * self.input_scale)
        mean = self.mean_head(features)
        # Bias-free features are odd. Their squares give an even variance, and
        # the log-scale bias lets the policy learn its spread at the origin.
        scale_features = features.square() if self.mean_head.bias is None else features
        log_std = self.log_std_head(scale_features).clamp(-20.0, 2.0)
        return mean, log_std

    def _squash(self, latent):
        actions = self.action_center + self.action_scale * latent.tanh()
        # Keep floating-point rounding at the endpoints within the action space.
        return actions.clamp(self.action_low, self.action_high)

    def _sample_latent(self, observations):
        mean, log_std = self(observations)
        noise = torch.randn_like(mean)
        return mean + log_std.exp() * noise, noise, log_std

    def sample(self, observations):
        """Return reparameterized actions and joint log densities of shape (B, 1)."""
        latent, noise, log_std = self._sample_latent(observations)
        # Preserve the sampled noise even if the latent rounds to its mean.
        gaussian_log_density = -0.5 * (noise.square() + math.log(2 * math.pi)) - log_std
        # Evaluate log(1 - tanh(latent)**2) before the action can round to a bound.
        log_tanh_jacobian = 2 * (math.log(2) - latent - F.softplus(-2 * latent))
        log_density = gaussian_log_density - log_tanh_jacobian - self.log_action_scale
        return self._squash(latent), log_density.sum(dim=-1, keepdim=True)

    def _observation_tensor(self, observation):
        return torch.as_tensor(
            observation, dtype=self.action_low.dtype, device=self.action_low.device
        )

    @torch.no_grad()
    def act(self, observation):
        """Evaluate deterministically with the transformed latent mean."""
        mean, _ = self(self._observation_tensor(observation))
        return self._squash(mean).cpu().numpy()

    @torch.no_grad()
    def sample_action(self, observation):
        """Draw one policy action for environment interaction."""
        latent, _, _ = self._sample_latent(self._observation_tensor(observation))
        return self._squash(latent).cpu().numpy()


class ContinuousQ(nn.Module):
    """Estimate one Q(s, a) per state-action pair, with batch shape (B, 1)."""

    def __init__(
        self,
        observation_dim,
        action_dim,
        hidden_dim=64,
        *,
        input_scale: ObservationScale = 1.0,
    ):
        super().__init__()
        self.register_buffer(
            "input_scale", torch.as_tensor(input_scale, dtype=torch.float32)
        )
        self.net = mlp(observation_dim + action_dim, 1, hidden_dim, activation=nn.ReLU)

    def forward(self, observations, actions):
        return self.net(torch.cat((observations * self.input_scale, actions), dim=-1))
