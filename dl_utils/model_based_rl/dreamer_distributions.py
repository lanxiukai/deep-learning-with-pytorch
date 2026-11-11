"""DreamerV3 numerical primitives, on the original reward/value axis."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def symlog(value: Tensor) -> Tensor:
    return value.sign() * value.abs().log1p()


def symexp(value: Tensor) -> Tensor:
    return value.sign() * value.abs().expm1()


def categorical_probabilities(logits: Tensor, unimix: float = 0.01) -> Tensor:
    probabilities = logits.float().softmax(-1)
    return (1 - unimix) * probabilities + unimix / logits.shape[-1]


def categorical_sample(
    probabilities: Tensor, generator: torch.Generator, *, straight_through=True
) -> Tensor:
    indices = torch.multinomial(
        probabilities.reshape(-1, probabilities.shape[-1]), 1, generator=generator
    )
    hard = F.one_hot(
        indices.reshape(probabilities.shape[:-1]), probabilities.shape[-1]
    ).float()
    return hard + (probabilities - probabilities.detach()) if straight_through else hard


def categorical_kl(first: Tensor, second: Tensor) -> Tensor:
    """Sum classes, then independent stochastic factors, leaving batch/time."""
    return (first * (first.log() - second.log())).sum((-1, -2))


def symexp_bins(count: int = 255) -> Tensor:
    if count < 3 or count % 2 != 1:
        raise ValueError(
            "This selected profile uses an odd bin count of at least three."
        )
    negative = symexp(torch.linspace(-20, 0, (count + 1) // 2))
    return torch.cat((negative, -negative[:-1].flip(0)))


def twohot_target(target: Tensor, bins: Tensor) -> Tensor:
    """Linear interpolation between neighboring bins on the original axis."""
    target = target.detach().float().clamp(bins[0], bins[-1])
    upper = torch.searchsorted(bins, target.contiguous(), right=True).clamp(
        1, len(bins) - 1
    )
    lower = upper - 1
    fraction = (target - bins[lower]) / (bins[upper] - bins[lower])
    return (
        F.one_hot(lower, len(bins)).float() * (1 - fraction[..., None])
        + F.one_hot(upper, len(bins)).float() * fraction[..., None]
    )


def twohot_loss(logits: Tensor, target: Tensor, bins: Tensor) -> Tensor:
    return -(twohot_target(target, bins) * logits.float().log_softmax(-1)).sum(-1)


def twohot_mean(logits: Tensor, bins: Tensor) -> Tensor:
    """Pair opposite bins before summing, preserving exact zero initialization."""
    probabilities = logits.float().softmax(-1)
    midpoint = (len(bins) - 1) // 2
    negative = (probabilities[..., :midpoint] * bins[:midpoint]).flip(-1)
    positive = probabilities[..., midpoint + 1 :] * bins[midpoint + 1 :]
    return (negative + positive).sum(-1) + probabilities[..., midpoint] * bins[midpoint]


def lambda_return(
    rewards: Tensor,
    continuation: Tensor,
    bootstrap: Tensor,
    last: Tensor,
    *,
    discount=1.0,
    lam=0.95,
) -> Tensor:
    """Arrival-indexed arrays [B,T] produce labels for positions 0..T-2.

    last ends the lambda chain, including at truncation, while continuation
    separately determines bootstrapping. A cutoff therefore retains bootstrap
    without joining the reset episode. The final reward is never discarded.
    """
    if (
        rewards.shape != continuation.shape
        or rewards.shape != bootstrap.shape
        or rewards.shape != last.shape
    ):
        raise ValueError("Return inputs must have matching [batch,time] shapes.")
    carry, targets = bootstrap[:, -1], []
    for time in range(rewards.shape[1] - 2, -1, -1):
        live = discount * continuation[:, time + 1]
        trace = lam * (1 - last[:, time + 1].float())
        carry = rewards[:, time + 1] + live * (
            (1 - trace) * bootstrap[:, time + 1] + trace * carry
        )
        targets.append(carry)
    return torch.stack(targets[::-1], 1)


class ReturnScale(nn.Module):
    """Official non-debiased 5th/95th percentile EMA, rate .01 and floor 1."""

    low: Tensor
    high: Tensor

    def __init__(self):
        super().__init__()
        self.register_buffer("low", torch.tensor(0.0))
        self.register_buffer("high", torch.tensor(0.0))

    @torch.no_grad()
    def update(self, returns: Tensor):
        low, high = torch.quantile(
            returns.detach().float().flatten(), torch.tensor([0.05, 0.95])
        )
        self.low.lerp_(low, 0.01)
        self.high.lerp_(high, 0.01)
        return (self.high - self.low).clamp_min(1.0)
