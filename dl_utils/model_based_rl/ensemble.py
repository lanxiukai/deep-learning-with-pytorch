"""Bootstrapped probability models of physical state increments, without trainers."""

import torch
from torch import nn

from dl_utils.deep_rl.networks import mlp


class ProbabilisticEnsemble(nn.Module):
    """Independent networks predict normalized delta means and learned variances.

    Fixed smooth log-variance bounds [-8,.5] prevent variance collapse/explosion.
    Every normalization statistic is supplied from real training transitions.
    No reward model is fitted: callers use the task's declared known reward.
    """

    input_mean: torch.Tensor
    input_std: torch.Tensor
    delta_mean: torch.Tensor
    delta_std: torch.Tensor

    def __init__(self, observation_dim, action_dim, *, members=3, width=64):
        super().__init__()
        self.observation_dim, self.action_dim = observation_dim, action_dim
        self.members = nn.ModuleList(
            [
                mlp(observation_dim + action_dim, 2 * observation_dim, width)
                for _ in range(members)
            ]
        )
        self.num_members = members
        self.register_buffer("input_mean", torch.zeros(observation_dim + action_dim))
        self.register_buffer("input_std", torch.ones(observation_dim + action_dim))
        self.register_buffer("delta_mean", torch.zeros(observation_dim))
        self.register_buffer("delta_std", torch.ones(observation_dim))

    @torch.no_grad()
    def fit_normalization(self, observations, actions, successors):
        inputs = torch.cat((observations, actions), dim=-1)
        delta = successors - observations
        self.input_mean.copy_(inputs.mean(dim=0))
        self.input_std.copy_(inputs.std(dim=0, unbiased=False).clamp_min(1e-3))
        self.delta_mean.copy_(delta.mean(dim=0))
        self.delta_std.copy_(delta.std(dim=0, unbiased=False).clamp_min(1e-4))

    def normalized_prediction(self, member, observations, actions):
        inputs = (
            torch.cat((observations, actions), dim=-1) - self.input_mean
        ) / self.input_std
        mean, raw_log_variance = self.members[member](inputs).chunk(2, dim=-1)
        log_variance = -8.0 + 8.5 * raw_log_variance.sigmoid()
        return mean, log_variance

    def nll(self, member, observations, actions, successors):
        mean, log_variance = self.normalized_prediction(member, observations, actions)
        target = (successors - observations - self.delta_mean) / self.delta_std
        # The log-variance term is essential; weighted squared error alone is incomplete.
        return (
            0.5
            * ((target - mean).square() * (-log_variance).exp() + log_variance)
            .sum(dim=-1)
            .mean()
        )

    def predict_member(self, member, observations, actions):
        mean, log_variance = self.normalized_prediction(member, observations, actions)
        return (
            self.delta_mean + self.delta_std * mean,
            self.delta_std.square() * log_variance.exp(),
        )

    @torch.no_grad()
    def sample(self, observations, actions, member_ids, *, generator):
        if len(member_ids) != len(observations) or (
            len(member_ids)
            and (member_ids.min() < 0 or member_ids.max() >= self.num_members)
        ):
            raise ValueError(
                "One valid ensemble member is required per state particle."
            )
        successors = torch.empty_like(observations)
        calls = 0
        for member in range(self.num_members):
            indices = torch.nonzero(member_ids == member, as_tuple=True)[0]
            if len(indices) == 0:
                continue
            mean, variance = self.predict_member(
                member, observations[indices], actions[indices]
            )
            noise = torch.randn(mean.shape, generator=generator, device=mean.device)
            successors[indices] = observations[indices] + mean + variance.sqrt() * noise
            calls += 1
        return successors, {
            "model_samples": len(observations),
            "model_forward_calls": calls,
        }

    @torch.no_grad()
    def moments(self, observations, actions):
        predictions = [
            self.predict_member(member, observations, actions)
            for member in range(self.num_members)
        ]
        means = torch.stack([value[0] for value in predictions])
        variances = torch.stack([value[1] for value in predictions])
        return (
            means.mean(dim=0),
            variances.mean(dim=0),
            means.var(dim=0, unbiased=False),
        )

    @torch.no_grad()
    def diagnostics(self, observations, actions, successors):
        mean, aleatoric, epistemic = self.moments(observations, actions)
        return {
            "held_out_delta_mse": float(
                (observations + mean - successors).square().mean()
            ),
            "held_out_nll": float(
                torch.stack(
                    [
                        self.nll(member, observations, actions, successors)
                        for member in range(self.num_members)
                    ]
                ).mean()
            ),
            "aleatoric_variance_mean": float(aleatoric.mean()),
            "ensemble_disagreement_mean": float(epistemic.mean()),
            "transitions": len(observations),
        }
