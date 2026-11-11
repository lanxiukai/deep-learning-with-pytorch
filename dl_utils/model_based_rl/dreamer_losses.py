"""Separate DreamerV3 losses with explicit stop-gradient boundaries."""

import torch
from torch.nn import functional as F

from dl_utils.model_based_rl.dreamer_distributions import (
    categorical_kl,
    categorical_probabilities,
    lambda_return,
    symlog,
    twohot_loss,
    twohot_mean,
)


def masked_mean(values, mask):
    return (values * mask).sum() / mask.sum().clamp_min(1)


def world_model_losses(model, observed, batch):
    feature = observed["features"]
    q, p = observed["posterior"], observed["prior"]
    dynamic_kl = categorical_kl(q.detach(), p).clamp_min(model.config.free_nats)
    representation_kl = categorical_kl(q, p.detach()).clamp_min(model.config.free_nats)
    observation = (
        (model.decoder(feature) - symlog(batch["observation"]).detach())
        .square()
        .sum(-1)
    )
    reward = twohot_loss(model.reward(feature), batch["reward"].float(), model.bins)
    # contdisc=True: gamma is in the soft label; imagination uses discount=1.
    continuation_target = (~batch["is_terminal"].bool()).float() * model.config.discount
    continuation = F.binary_cross_entropy_with_logits(
        model.continuation(feature).squeeze(-1), continuation_target, reduction="none"
    )
    mask = batch["valid"].float()
    return {
        key: masked_mean(value, mask)
        for key, value in (
            ("observation", observation),
            ("reward", reward),
            ("continuation", continuation),
            ("dynamic_kl", dynamic_kl),
            ("representation_kl", representation_kl),
        )
    }


def imagination_losses(model, imagined, *, update_scale: bool):
    """States/actions/targets frozen; actor uses only REINFORCE score gradients."""
    features, actions = imagined["features"].detach(), imagined["actions"].detach()
    value_logits = model.critic(features)
    with torch.no_grad():
        values = twohot_mean(value_logits.detach(), model.bins)
        rewards = twohot_mean(model.reward(features), model.bins)
        continuation = model.continuation(features).squeeze(-1).sigmoid()
        targets = lambda_return(
            rewards,
            continuation,
            values,
            torch.zeros_like(continuation),
            discount=1.0,
            lam=model.config.lam,
        )
        # Official start convention: includes predicted continuation of s_0.
        weights = continuation.cumprod(1)[:, :-1]
        slow_values = twohot_mean(model.slow_critic(features), model.bins)
        scale = (
            model.return_scale.update(targets)
            if update_scale
            else (model.return_scale.high - model.return_scale.low).clamp_min(1.0)
        )
        advantages = (targets - values[:, :-1]) / scale
    probabilities = categorical_probabilities(
        model.actor(features[:, :-1]), model.config.actor_unimix
    )
    log_probability = probabilities.log().gather(-1, actions[..., None]).squeeze(-1)
    entropy = -(probabilities * probabilities.log()).sum(-1)
    actor_loss = -(
        weights * (log_probability * advantages + model.config.entropy * entropy)
    ).mean()
    value_loss = (
        weights
        * (
            twohot_loss(value_logits[:, :-1], targets, model.bins)
            + twohot_loss(value_logits[:, :-1], slow_values[:, :-1], model.bins)
        )
    ).mean()
    return (
        actor_loss,
        value_loss,
        targets.detach(),
        {
            "imagined_reward_mean": rewards.mean().item(),
            "imagined_return_mean": targets.mean().item(),
            "return_scale": scale.item(),
            "imagined_weight_mean": weights.mean().item(),
            "actor_entropy": entropy.detach().mean().item(),
            "twohot_overflow_fraction": (targets.abs() > model.bins[-1])
            .float()
            .mean()
            .item(),
        },
    )


def replay_value_loss(model, observed, batch, imagination_start_returns):
    """Real rewards and imagined on-policy annotations; gradients enter representation.

    The official lambda-return helper does not read its nominal val argument
    in this version: both one-step and lambda boundary bootstraps are the
    corresponding imagined starting returns. slowtar=False, slowreg=1.
    """
    with torch.no_grad():
        bootstrap = torch.zeros_like(batch["reward"], dtype=torch.float32)
        bootstrap[batch["valid"]] = imagination_start_returns.detach()
        targets = lambda_return(
            batch["reward"].float(),
            (~batch["is_terminal"].bool()).float(),
            bootstrap,
            batch["is_last"],
            discount=model.config.discount,
            lam=model.config.lam,
        )
        slow_values = twohot_mean(
            model.slow_critic(observed["features"].detach()), model.bins
        )
    # Keep this representation graph: repval_grad=True in the selected config.
    logits = model.critic(observed["features"][:, :-1])
    losses = twohot_loss(logits, targets, model.bins) + twohot_loss(
        logits, slow_values[:, :-1], model.bins
    )
    paired = (
        batch["valid"][:, :-1]
        & batch["valid"][:, 1:]
        & ~batch["is_last"][:, :-1].bool()
    )
    return masked_mean(losses, paired.float()), targets.detach()
