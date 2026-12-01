"""Generalized advantages and clipped or ordinary policy-ratio updates on rollouts."""

import torch


@torch.no_grad()
def gae(rewards, values, next_values, terminated, truncated, gamma, trace_decay):
    """Return advantages and critic targets along the leading time dimension.

    Only termination masks the successor value. Both termination and truncation
    stop the backward trace at an episode boundary.
    """
    bootstrap = (~terminated.bool()).to(values.dtype)
    continuation = (~(terminated.bool() | truncated.bool())).to(values.dtype)
    delta = rewards + gamma * bootstrap * next_values - values
    advantage = torch.zeros_like(delta)
    tail = torch.zeros_like(delta[0])
    for time in range(len(rewards) - 1, -1, -1):
        tail = delta[time] + gamma * trace_decay * continuation[time] * tail
        advantage[time] = tail
    return advantage, advantage + values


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
):
    """Compute GAE once, then reuse the fixed weights and critic targets across epochs."""
    rollout_steps = len(batch["actions"])
    metrics = []
    raw_advantage, returns = gae(
        batch["rewards"][:, None],
        batch["old_value"][:, None],
        batch["next_value"][:, None],
        batch["terminated"][:, None],
        batch["truncated"][:, None],
        gamma,
        trace_decay,
    )
    advantage = (raw_advantage - raw_advantage.mean()) / (
        raw_advantage.std(unbiased=False) + 1e-8
    )
    old_log_prob = batch["old_log_prob"][:, None].detach()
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
                    advantage[indices],
                    clip_ratio,
                )
            else:
                surrogate = ppo_unclipped_objective(
                    log_prob, old_log_prob[indices], advantage[indices]
                )
            entropy = distribution.entropy().mean()
            actor_loss = -surrogate.mean() - entropy_coefficient * entropy
            value_loss = (
                0.5 * (value(batch["obs"][indices]) - returns[indices]).square().mean()
            )
            optimizers["actor"].zero_grad()
            actor_loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), 0.5)
            optimizers["actor"].step()
            optimizers["value"].zero_grad()
            value_loss.backward()
            torch.nn.utils.clip_grad_norm_(value.parameters(), 0.5)
            optimizers["value"].step()
            with torch.no_grad():
                ratio = (log_prob - old_log_prob[indices]).exp()
                active_clip = (
                    ((advantage[indices] > 0) & (ratio > 1 + clip_ratio))
                    | ((advantage[indices] < 0) & (ratio < 1 - clip_ratio))
                ) & (variant == "ppo_clip")
                metrics.append(
                    [
                        float(actor_loss.detach()),
                        float(value_loss.detach()),
                        float((old_log_prob[indices] - log_prob).mean()),
                        float(((ratio - 1).abs() > clip_ratio).float().mean()),
                        float(entropy),
                        float(active_clip.float().mean()),
                    ]
                )
    # Compare both surrogates on the same actions after the last epoch.
    with torch.no_grad():
        final_log_prob = actor.distribution(batch["obs"]).log_prob(batch["actions"])[
            :, None
        ]
        unclipped = ppo_unclipped_objective(final_log_prob, old_log_prob, advantage)
        clipped = ppo_clipped_objective(
            final_log_prob, old_log_prob, advantage, clip_ratio
        )
    records = {
        **{k: v.numpy() for k, v in batch.items()},
        "raw_advantage": raw_advantage.numpy(),
        "actor_advantage": advantage.numpy(),
        "returns": returns.numpy(),
        "old_log_prob_snapshot": old_log_prob.numpy(),
        "post_update_log_prob": final_log_prob.numpy(),
        "post_update_unclipped_surrogate": unclipped.numpy(),
        "post_update_clipped_surrogate": clipped.numpy(),
    }
    return records, metrics
