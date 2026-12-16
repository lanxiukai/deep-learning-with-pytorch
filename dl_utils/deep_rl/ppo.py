"""PPO-Penalty, PPO-Clip and the ordinary policy-ratio surrogate."""

import torch
from torch.distributions import Categorical, kl_divergence

from dl_utils.deep_rl.gae import rollout_advantages


def _policy_ratio(log_prob, old_log_prob):
    # The log-probability difference gives the new-to-old log ratio.
    return (log_prob - old_log_prob.detach()).exp()


def ppo_unclipped_objective(log_prob, old_log_prob, advantage):
    """Per-step surrogate shared by the penalty and baseline updates."""
    return _policy_ratio(log_prob, old_log_prob) * advantage.detach()


def ppo_penalty_objective(log_prob, old_log_prob, advantage, kl, beta):
    """Subtract the full action-distribution KL at each sampled state."""
    return ppo_unclipped_objective(log_prob, old_log_prob, advantage) - beta * kl


def kl_target_band(target_kl):
    """Keep beta unchanged inside this interval, including its endpoints."""
    return target_kl / 1.5, target_kl * 1.5


def adapt_kl_penalty(beta, mean_kl, target_kl):
    """Choose the next rollout's coefficient from the final full-batch KL."""
    lower, upper = kl_target_band(target_kl)
    # A larger policy change calls for a stronger penalty on the next rollout.
    if mean_kl < lower:
        return beta / 2
    if mean_kl > upper:
        return beta * 2
    return beta


def ppo_clipped_objective(log_prob, old_log_prob, advantage, clip_ratio):
    ratio = _policy_ratio(log_prob, old_log_prob)
    clipped = ratio.clamp(1 - clip_ratio, 1 + clip_ratio)
    advantage = advantage.detach()
    # Beyond the clip band, cap the gain from raising action probability
    # for positive advantages or lowering it for negative advantages.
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

    Return the final full-batch KL for adapting PPO-Penalty.
    """
    critic = value

    # The rollout has T observations (T, D) and T sampled actions (T,).
    states, actions = batch["obs"], batch["actions"]
    old_log_prob = batch["old_log_prob"].detach()
    # Standardize the actor's advantages and keep the critic targets in reward units.
    advantage, targets = rollout_advantages(batch, gamma, trace_decay)

    # The ratio uses the sampled-action log probabilities (T,). Save the full
    # old logits (T, A) before any updates when the penalty or diagnostics need KL.
    needs_kl = variant == "ppo_penalty" or epoch_diagnostics is not None
    with torch.no_grad():
        old_logits = actor(states) if needs_kl else None

    mean_kl = None
    for epoch in range(1, epochs + 1):
        order = shuffle_rng.permutation(len(states))
        for start in range(0, len(states), minibatch_size):
            indices = order[start : start + minibatch_size]

            # Compare the current actor with the rollout policy on the sampled actions.
            distribution = actor.distribution(states[indices])
            log_prob = distribution.log_prob(actions[indices])
            old_logp, adv = old_log_prob[indices], advantage[indices]

            if variant == "ppo_penalty" and old_logits is not None:
                # Sum over actions for one KL(old || current) per state (B,).
                old_policy = Categorical(logits=old_logits[indices])
                kl = kl_divergence(old_policy, distribution)
                surrogate = ppo_penalty_objective(log_prob, old_logp, adv, kl, beta)
            elif variant == "ppo_clip":
                surrogate = ppo_clipped_objective(log_prob, old_logp, adv, clip_ratio)
            else:
                surrogate = ppo_unclipped_objective(log_prob, old_logp, adv)

            # The actor maximizes the surrogate plus an entropy bonus.
            entropy = distribution.entropy().mean()
            actor_loss = -surrogate.mean() - entropy_coefficient * entropy

            # Regress the (B,) critic predictions against the fixed GAE targets.
            value_error = critic(states[indices]).squeeze(-1) - targets[indices]
            value_loss = 0.5 * value_error.square().mean()

            optimizers["actor"].zero_grad()
            actor_loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), 0.5)
            optimizers["actor"].step()

            optimizers["critic"].zero_grad()
            value_loss.backward()
            torch.nn.utils.clip_grad_norm_(critic.parameters(), 0.5)
            optimizers["critic"].step()

        # Measure full-rollout KL for requested diagnostics after each epoch.
        # The penalty update also needs this value after the final epoch.
        adapt_penalty = variant == "ppo_penalty" and epoch == epochs
        if adapt_penalty or epoch_diagnostics is not None:
            with torch.no_grad():
                old_policy = Categorical(logits=old_logits)
                current = actor.distribution(states)
                mean_kl = kl_divergence(old_policy, current).mean().item()

                if epoch_diagnostics is not None:
                    # Track the fraction of ratios outside the clip band.
                    ratio = (current.log_prob(actions) - old_log_prob).exp()
                    outside = (ratio < 1 - clip_ratio) | (ratio > 1 + clip_ratio)
                    epoch_diagnostics.append((outside.float().mean().item(), mean_kl))

    return mean_kl
