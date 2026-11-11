"""Input-normalized bounded policies with self-contained deployment state."""

import torch
from torch import nn

from dl_utils.deep_rl.networks import SquashedGaussianActor


class NormalizedGaussianPolicy(nn.Module):
    observation_mean: torch.Tensor
    observation_std: torch.Tensor

    def __init__(
        self, observation_mean, observation_std, action_low, action_high, hidden_dim=64
    ):
        super().__init__()
        mean = torch.as_tensor(observation_mean, dtype=torch.float32)
        std = torch.as_tensor(observation_std, dtype=torch.float32)
        if (
            mean.ndim != 1
            or mean.shape != std.shape
            or not torch.isfinite(mean).all()
            or not torch.isfinite(std).all()
            or not torch.all(std > 0)
        ):
            raise ValueError(
                "Normalization needs finite matching vectors and positive scales."
            )
        self.register_buffer("observation_mean", mean)
        self.register_buffer("observation_std", std)
        self.distribution = SquashedGaussianActor(
            len(mean), action_low, action_high, hidden_dim
        )

    def normalize(self, observations):
        return (observations - self.observation_mean) / self.observation_std

    def forward(self, observations):
        return self.distribution(self.normalize(observations))

    def sample(self, observations, *, deterministic=False, generator=None):
        return self.distribution.sample(
            self.normalize(observations),
            deterministic=deterministic,
            generator=generator,
        )

    def log_prob(self, observations, actions):
        return self.distribution.log_prob(self.normalize(observations), actions)


def dataset_policy_config(dataset, *, hidden_dim=64):
    normalization = dataset.metadata["normalization"]
    return {
        "observation_mean": normalization["observation_mean"],
        "observation_std": normalization["observation_std"],
        "action_low": dataset.metadata["action_low"],
        "action_high": dataset.metadata["action_high"],
        "hidden_dim": hidden_dim,
    }


def load_policy(path):
    """Load an internally produced checkpoint's actor without loading its dataset."""
    payload = torch.load(path, map_location="cpu", weights_only=False)
    config = payload["training_state"]["extra"]["policy_config"]
    policy = NormalizedGaussianPolicy(**config)
    policy.load_state_dict(payload["models"]["actor"])
    return policy.eval(), payload["training_state"]["counters"]
