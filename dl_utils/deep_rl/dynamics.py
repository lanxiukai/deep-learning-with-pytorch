"""Bootstrapped Gaussian state-delta models trained on real transitions."""

import numpy as np
import torch
from torch import nn


class _GaussianDelta(nn.Module):
    """Predict a diagonal Gaussian over standardized state deltas."""

    def __init__(self, input_dim, observation_dim, hidden_dim):
        super().__init__()
        # D = observation_dim, A = action dimension, H = hidden_dim.
        # Layer widths D + A -> H -> H -> 2D.
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 2 * observation_dim),
        )

    def forward(self, inputs):
        # B = batch size. inputs (B, D+A) = standardized [obs, action].
        # Network output (B, 2D) with D means followed by D raw scale logits.
        mean, scale_logits = self.network(inputs).chunk(2, dim=-1)
        # Smooth log-variance bounds [-10, 2]. The offset gives near-unit variance
        # for logits near zero.
        log_variance = -10.0 + 12.0 * torch.sigmoid(scale_logits + 1.5)
        # Gaussian parameters for next_obs - obs in standardized delta units.
        return mean, log_variance  # (B, D) each


class DynamicsModelEnsemble:
    """Fit independent diagonal Gaussian models of the continuous state delta.

    Inputs and deltas are standardized using the first real dataset. Later fits
    reuse these coordinates and continue training on fresh bootstrap samples
    from the accumulated replay. Predictions use the original state units.
    """

    def __init__(
        self, observation_dim, action_dim, *, num_members=5, hidden_dim=64, lr=1e-3
    ):
        # D = observation_dim, A = action_dim.
        self.observation_dim = observation_dim
        self.action_dim = action_dim
        self.num_members = num_members
        self.members = tuple(
            _GaussianDelta(observation_dim + action_dim, observation_dim, hidden_dim)
            for _ in range(num_members)
        )
        # One Adam optimizer per member, paired by tuple index.
        self._optimizers = tuple(
            torch.optim.Adam(member.parameters(), lr=lr) for member in self.members
        )
        self._input_mean = None

    def _inputs(self, states, actions):
        # B aligned rows of states (B, D) and actions (B, A).
        states = np.asarray(states, dtype=np.float32)
        actions = np.asarray(actions, dtype=np.float32)
        return states, np.concatenate((states, actions), axis=1)  # (B, D), (B, D+A)

    def fit(self, real_replay, rng, *, epochs=20, batch_size=128):
        """Fit one fixed, independently resampled bootstrap dataset per member."""
        size = len(real_replay)  # N stored real transitions
        states, inputs = self._inputs(
            real_replay.data["obs"][:size], real_replay.data["actions"][:size]
        )  # (N, D), (N, D+A)
        deltas = real_replay.data["next_obs"][:size] - states  # (N, D)
        # First fit sets shared statistics (D+A,) for inputs and (D,) for deltas.
        if self._input_mean is None:
            self._input_mean = inputs.mean(axis=0)
            self._input_scale = inputs.std(axis=0).clip(min=1e-6)
            self._delta_mean = deltas.mean(axis=0)
            self._delta_scale = deltas.std(axis=0).clip(min=1e-6)
        # Standardized model inputs (N, D+A) and delta targets (N, D).
        inputs = torch.from_numpy((inputs - self._input_mean) / self._input_scale)
        targets = torch.from_numpy((deltas - self._delta_mean) / self._delta_scale)

        for member, optimizer in zip(self.members, self._optimizers, strict=True):
            # (N,) indices sampled with replacement once per member per fit.
            bootstrap = rng.integers(size, size=size)
            for _ in range(epochs):
                order = rng.permutation(bootstrap)  # reshuffle the same (N,) indices
                for start in range(0, size, batch_size):
                    # B = actual minibatch size, at most batch_size.
                    indices = order[start : start + batch_size]  # (B,)
                    mean, log_variance = member(inputs[indices])  # (B, D) each
                    squared_error = (targets[indices] - mean).square()
                    # Diagonal Gaussian negative log likelihood up to a constant.
                    terms = squared_error * (-log_variance).exp() + log_variance
                    loss = 0.5 * terms.mean()  # scalar, average over B x D terms
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    optimizer.step()

    @torch.no_grad()
    def predict(self, states, actions, member_indices):
        """Return float32 next-state means and variances for the given members."""
        states, inputs = self._inputs(states, actions)
        member_indices = np.asarray(member_indices)  # (B,) one member ID per row
        inputs = torch.from_numpy((inputs - self._input_mean) / self._input_scale)
        # Standardized delta parameters (B, D), aligned to the original input rows.
        delta_mean, log_variance = np.empty_like(states), np.empty_like(states)
        for index, member in enumerate(self.members):
            rows = np.flatnonzero(member_indices == index)  # (K,)
            if rows.size:
                # K = len(rows). Mean and log variance (K, D) each.
                mean, scale = member(inputs[rows])
                delta_mean[rows] = mean.numpy()
                log_variance[rows] = scale.numpy()
        # Return mean and variance (B, D) in the original observation units.
        # next_obs mean = states + delta mean. next_obs variance = delta variance.
        return (
            states + self._delta_mean + delta_mean * self._delta_scale,
            np.exp(log_variance) * self._delta_scale**2,
        )

    def sample(self, states, actions, member_indices, rng):
        """Sample one next observation per row using its selected member and rng."""
        mean, variance = self.predict(states, actions, member_indices)  # (B, D) each
        # Independent standard-normal noise for each sample and state component.
        noise = rng.standard_normal(mean.shape, dtype=np.float32)
        return mean + np.sqrt(variance) * noise  # next_obs (B, D)
