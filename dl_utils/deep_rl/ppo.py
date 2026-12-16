"""PPO-Penalty, PPO-Clip and the ordinary policy-ratio surrogate."""

import torch
from torch.distributions import Categorical, kl_divergence

from dl_utils.deep_rl.gae import rollout_advantages


def _policy_ratio(log_prob, old_log_prob, advantage):
    if log_prob.shape != old_log_prob.shape or log_prob.shape != advantage.shape:
        raise ValueError("Log probabilities and advantages must have identical shapes.")
    return (log_prob - old_log_prob.detach()).exp()


def ppo_unclipped_objective(log_prob, old_log_prob, advantage):
    """Per-step surrogate shared by the penalty and baseline updates."""
    return _policy_ratio(log_prob, old_log_prob, advantage) * advantage.detach()


def ppo_penalty_objective(log_prob, old_log_prob, advantage, kl, beta):
    """Subtract the full action-distribution KL at each sampled state."""
    if kl.shape != log_prob.shape:
        raise ValueError("Expected one KL divergence per sampled action.")
    return ppo_unclipped_objective(log_prob, old_log_prob, advantage) - beta * kl


def kl_target_band(target_kl):
    """Keep beta unchanged inside this interval, including its endpoints."""
    return target_kl / 1.5, target_kl * 1.5


def adapt_kl_penalty(beta, mean_kl, target_kl):
    """Choose the next rollout's coefficient from the final full-batch KL."""
    lower, upper = kl_target_band(target_kl)
    if mean_kl < lower:
        return beta / 2
    if mean_kl > upper:
        return beta * 2
    return beta


def ppo_clipped_objective(log_prob, old_log_prob, advantage, clip_ratio):
    ratio = _policy_ratio(log_prob, old_log_prob, advantage)
    clipped = ratio.clamp(1 - clip_ratio, 1 + clip_ratio)
    advantage = advantage.detach()
    return torch.minimum(ratio * advantage, clipped * advantage)


def update_ppo_rollout(
    batch,
    actor,
    value,
    optimizers,
    shuffle_rng,
    *,
    variant,
    beta,
    clip_ratio,
    entropy_coefficient,
    epochs,
    gamma,
    minibatch_size,
    trace_decay,
    epoch_diagnostics=None,
):
    """Keep the sampling policy, GAE labels and beta fixed across all epochs.

    Return minibatch losses and the final mean KL when measured.
    """
    states, actions = batch["obs"], batch["actions"]
    old_log_prob = batch["old_log_prob"].detach()
    advantage, returns = rollout_advantages(batch, gamma, trace_decay)
    # The ratio uses just the sampled action. KL needs every action at each state.
    with torch.no_grad():
        old_logits = actor(states)

    actor_losses, value_losses = [], []
    mean_kl = None
    for epoch in range(1, epochs + 1):
        order = shuffle_rng.permutation(len(states))
        for start in range(0, len(states), minibatch_size):
            indices = order[start : start + minibatch_size]
            distribution = actor.distribution(states[indices])
            log_prob = distribution.log_prob(actions[indices])
            old_logp, adv = old_log_prob[indices], advantage[indices]
            if variant == "ppo_penalty":
                old_policy = Categorical(logits=old_logits[indices])
                kl = kl_divergence(old_policy, distribution)
                surrogate = ppo_penalty_objective(log_prob, old_logp, adv, kl, beta)
            elif variant == "ppo_clip":
                surrogate = ppo_clipped_objective(log_prob, old_logp, adv, clip_ratio)
            elif variant == "unclipped_ratio":
                surrogate = ppo_unclipped_objective(log_prob, old_logp, adv)
            else:
                raise ValueError(f"Unknown PPO variant {variant!r}")

            entropy = distribution.entropy().mean()
            actor_loss = -surrogate.mean() - entropy_coefficient * entropy
            value_error = value(states[indices]).squeeze(-1) - returns[indices]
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

        # For adaptation use one full-batch KL after the last optimizer step.
        adapt_penalty = variant == "ppo_penalty" and epoch == epochs
        if adapt_penalty or epoch_diagnostics is not None:
            with torch.no_grad():
                old_policy = Categorical(logits=old_logits)
                current = actor.distribution(states)
                mean_kl = kl_divergence(old_policy, current).mean().item()
                if epoch_diagnostics is not None:
                    ratio = (current.log_prob(actions) - old_log_prob).exp()
                    outside = (ratio < 1 - clip_ratio) | (ratio > 1 + clip_ratio)
                    epoch_diagnostics.append((outside.float().mean().item(), mean_kl))
    return actor_losses, value_losses, mean_kl
