"""Fixed midpoint quantiles and pairwise quantile-Huber DQN primitives.

Historical pinned tutorial: 7.3f, QR equations (4.1), (4.3), (4.4), ai-notebooks
16ff2bc193f898af62d9cc438a9a2a17cc1bb4bc. The retained extension is map-only
in current 7.1 section6.1 at ai-notebooks@a9023af; it is not a curriculum task.
Positions carry equal mass; actions maximize their mean, without a softmax.
Callers own replay, exploration, optimizer budgets and target-copy clocks.
"""

import torch
from torch import Tensor, nn

from dl_utils.deep_rl.networks import DiscreteQ


class QuantileQ(nn.Module):
    taus: Tensor

    def __init__(self, observation_dim, num_actions, num_quantiles=32, hidden_dim=64):
        super().__init__()
        self.num_actions = num_actions
        self.num_quantiles = num_quantiles
        # Exactly the existing scalar DQN feature trunk; only the head grows.
        self.network = DiscreteQ(
            observation_dim, num_actions * num_quantiles, hidden_dim
        )
        self.register_buffer(
            "taus",
            (torch.arange(num_quantiles, dtype=torch.float32) + 0.5) / num_quantiles,
        )

    def forward(self, observations):
        values = self.network(observations)
        return values.reshape(*values.shape[:-1], self.num_actions, self.num_quantiles)

    def action_values(self, observations):
        return self(observations).mean(-1)


def quantile_huber_loss(prediction: Tensor, target: Tensor, taus: Tensor, kappa=1.0):
    """Average all B×K_pred×K_target pairs, with Huber/kappa normalization.

    The indicator and target locations are fixed labels; the prediction index
    selects tau. Matching only diagonal quantiles defines a different loss.
    """
    residual = target.detach()[:, None, :] - prediction[:, :, None]
    magnitude = residual.abs()
    huber = torch.where(
        magnitude <= kappa, 0.5 * residual.square(), kappa * (magnitude - 0.5 * kappa)
    )
    weights = (taus.detach()[None, :, None] - (residual.detach() < 0).float()).abs()
    return (weights * huber / kappa).mean()


@torch.no_grad()
def quantile_targets(target_network, next_observations, rewards, terminated, gamma):
    """DQN-style selection/evaluation by the target network's quantile mean.

    True terminal rows retain only their reward and do not query successors;
    external cutoffs remain live. This is not a Double-DQN variant.
    """
    result = rewards.expand(-1, target_network.num_quantiles).clone()
    live = ~terminated[:, 0].bool()
    if live.any():
        positions = target_network(next_observations[live])
        actions = positions.mean(-1).argmax(-1)
        selected = positions[torch.arange(len(actions), device=actions.device), actions]
        result[live] += gamma * selected
    return result
