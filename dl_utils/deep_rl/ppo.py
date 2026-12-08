"""Clipped or ordinary policy-ratio updates on rollouts."""

import torch

from dl_utils.deep_rl.gae import rollout_advantages


def _policy_ratio(log_prob, old_log_prob, advantage):
    if log_prob.shape != old_log_prob.shape or log_prob.shape != advantage.shape:
        raise ValueError("Log probabilities and advantages must have identical shapes.")
    return (log_prob - old_log_prob.detach()).exp()


def ppo_unclipped_objective(log_prob, old_log_prob, advantage):
    """Ordinary ratio surrogate with the same frozen data as PPO-Clip."""
    return _policy_ratio(log_prob, old_log_prob, advantage) * advantage.detach()


def ppo_clipped_objective(log_prob, old_log_prob, advantage, clip_ratio):
    ratio = _policy_ratio(log_prob, old_log_prob, advantage)
    return torch.minimum(
        ratio * advantage.detach(),
        ratio.clamp(1 - clip_ratio, 1 + clip_ratio) * advantage.detach(),
    )


def update_ppo_rollout(
    batch,
    actor,
    value,
    optimizers,
    shuffle_rng,
    *,
    variant,
    clip_ratio,
    entropy_coefficient,
    epochs,
    gamma,
    minibatch_size,
    trace_decay,
    epoch_diagnostics=None,
):
    """Compute GAE once, then reuse the fixed weights and critic targets across epochs."""
    rollout_steps = len(batch["actions"])
    actor_losses, value_losses = [], []
    advantage, returns = rollout_advantages(batch, gamma, trace_decay)
    old_log_prob = batch["old_log_prob"][:, None].detach()
    with torch.no_grad():
        old_distribution = (
            actor.distribution(batch["obs"]) if epoch_diagnostics is not None else None
        )
    for _ in range(epochs):
        order = shuffle_rng.permutation(rollout_steps)
        for start in range(0, rollout_steps, minibatch_size):
            indices = order[start : start + minibatch_size]
            distribution = actor.distribution(batch["obs"][indices])
            log_prob = distribution.log_prob(batch["actions"][indices])[:, None]
            if variant == "ppo_clip":
                surrogate = ppo_clipped_objective(
                    log_prob,
                    old_log_prob[indices],
                    advantage[indices, None],
                    clip_ratio,
                )
            else:
                surrogate = ppo_unclipped_objective(
                    log_prob, old_log_prob[indices], advantage[indices, None]
                )
            entropy = distribution.entropy().mean()
            actor_loss = -surrogate.mean() - entropy_coefficient * entropy
            value_error = value(batch["obs"][indices]) - returns[indices, None]
            value_loss = 0.5 * value_error.square().mean()
            optimizers["actor"].zero_grad()
            actor_loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), 0.5)
            optimizers["actor"].step()
            optimizers["value"].zero_grad()
            value_loss.backward()
            torch.nn.utils.clip_grad_norm_(value.parameters(), 0.5)
            optimizers["value"].step()
            actor_losses.append(actor_loss.item())
            value_losses.append(value_loss.item())
        if epoch_diagnostics is not None and old_distribution is not None:
            with torch.no_grad():
                current = actor.distribution(batch["obs"])
                ratio = (current.log_prob(batch["actions"]) - old_log_prob[:, 0]).exp()
                outside = (ratio < 1 - clip_ratio) | (ratio > 1 + clip_ratio)
                kl = torch.distributions.kl_divergence(old_distribution, current)
                epoch_diagnostics.append(
                    (outside.float().mean().item(), kl.mean().item())
                )
    return actor_losses, value_losses
