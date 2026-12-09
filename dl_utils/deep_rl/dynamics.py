"""Bootstrapped Gaussian state-delta models trained on real transitions."""

import numpy as np
import torch
from torch import nn


class _GaussianDelta(nn.Module):
    def __init__(self, input_dim, observation_dim, hidden_dim):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 2 * observation_dim),
        )

    def forward(self, inputs):
        mean, scale_logits = self.network(inputs).chunk(2, dim=-1)
        # Smooth bounds on log variance in normalized delta units. The offset
        # gives an initial log variance near zero while allowing precise fits.
        log_variance = -10.0 + 12.0 * torch.sigmoid(scale_logits + 1.5)
        return mean, log_variance


class DynamicsEnsemble:
    """Fit independent diagonal Gaussian models of the continuous state delta.

    Inputs and deltas are standardized using the first real dataset. Later fits
    reuse these coordinates and continue training on fresh bootstrap samples
    from the accumulated replay. Predictions use the original state units.
    """

    def __init__(self, observation_dim, action_dim, *, num_members=5, hidden_dim=64):
        if min(observation_dim, action_dim, num_members, hidden_dim) <= 0:
            raise ValueError("model dimensions and ensemble size must be positive")
        self.observation_dim = observation_dim
        self.action_dim = action_dim
        self.num_members = num_members
        self.members = tuple(
            _GaussianDelta(observation_dim + action_dim, observation_dim, hidden_dim)
            for _ in range(num_members)
        )
        self._optimizers = tuple(
            torch.optim.Adam(member.parameters(), lr=1e-3) for member in self.members
        )
        self._input_mean = None

    def _inputs(self, states, actions):
        states = np.asarray(states, dtype=np.float32)
        actions = np.asarray(actions, dtype=np.float32)
        if states.ndim != 2 or states.shape[1] != self.observation_dim:
            raise ValueError(
                "expected a batch of states with shape (N, observation_dim)"
            )
        if actions.shape != (len(states), self.action_dim):
            raise ValueError("expected a batch of actions with shape (N, action_dim)")
        return states, np.concatenate((states, actions), axis=1)

    def fit(self, real_replay, rng, *, epochs=20, batch_size=128):
        """Fit one fixed, independently resampled bootstrap dataset per member."""
        if epochs <= 0 or batch_size <= 0:
            raise ValueError("epochs and batch_size must be positive")
        size = len(real_replay)
        if size == 0:
            raise ValueError("at least one real transition is required")
        states, inputs = self._inputs(
            real_replay.data["obs"][:size], real_replay.data["actions"][:size]
        )
        deltas = real_replay.data["next_obs"][:size] - states
        if self._input_mean is None:
            self._input_mean = inputs.mean(axis=0)
            self._input_scale = inputs.std(axis=0).clip(min=1e-6)
            self._delta_mean = deltas.mean(axis=0)
            self._delta_scale = deltas.std(axis=0).clip(min=1e-6)
        inputs = torch.from_numpy((inputs - self._input_mean) / self._input_scale)
        targets = torch.from_numpy((deltas - self._delta_mean) / self._delta_scale)

        for member, optimizer in zip(self.members, self._optimizers, strict=True):
            bootstrap = rng.integers(size, size=size)
            for _ in range(epochs):
                order = rng.permutation(bootstrap)
                for start in range(0, size, batch_size):
                    indices = order[start : start + batch_size]
                    mean, log_variance = member(inputs[indices])
                    squared_error = (targets[indices] - mean).square()
                    # Diagonal Gaussian negative log likelihood up to a constant.
                    terms = squared_error * (-log_variance).exp() + log_variance
                    loss = 0.5 * terms.mean()
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    optimizer.step()

    @torch.no_grad()
    def predict(self, states, actions, member_indices):
        """Return float32 next-state means and variances for the given members."""
        if self._input_mean is None:
            raise RuntimeError("fit the dynamics ensemble before making predictions")
        states, inputs = self._inputs(states, actions)
        member_indices = np.asarray(member_indices)
        if (
            member_indices.shape != (len(states),)
            or not np.issubdtype(member_indices.dtype, np.integer)
            or np.any(member_indices < 0)
            or np.any(member_indices >= self.num_members)
        ):
            raise ValueError("expected one valid ensemble member index per state")
        inputs = torch.from_numpy((inputs - self._input_mean) / self._input_scale)
        delta_mean, log_variance = np.empty_like(states), np.empty_like(states)
        for index, member in enumerate(self.members):
            rows = np.flatnonzero(member_indices == index)
            if rows.size:
                mean, scale = member(inputs[rows])
                delta_mean[rows] = mean.numpy()
                log_variance[rows] = scale.numpy()
        return (
            states + self._delta_mean + delta_mean * self._delta_scale,
            np.exp(log_variance) * self._delta_scale**2,
        )

    def sample(self, states, actions, member_indices, rng):
        """Sample one next observation per row using its selected member and rng."""
        mean, variance = self.predict(states, actions, member_indices)
        noise = rng.standard_normal(mean.shape, dtype=np.float32)
        return mean + np.sqrt(variance) * noise
