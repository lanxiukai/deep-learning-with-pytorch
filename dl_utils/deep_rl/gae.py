"""Generalized advantage estimation and rollout targets."""

import torch


@torch.no_grad()
def gae(rewards, values, next_values, terminated, truncated, gamma, trace_decay):
    """Return advantages and critic targets along the leading time dimension."""
    # Rollout tensors (T,) for one environment, T = sampled steps.
    # rewards[t] = R_{t+1}, values[t] = V_old(S_t).
    # next_values[t] = V_old(S_{t+1}) before any environment reset.
    # terminated[t], truncated[t] = episode end flags after step t.
    # gamma, trace_decay = scalar discount and GAE lambda.

    # Bootstrap through truncation, with zero next-state contribution at termination.
    bootstrap = (~terminated.bool()).to(values.dtype)  # (T,)
    # Stop the advantage trace at either kind of episode boundary.
    continuation = (~(terminated.bool() | truncated.bool())).to(values.dtype)  # (T,)
    delta = rewards + gamma * bootstrap * next_values - values  # TD errors (T,)

    advantage = torch.zeros_like(delta)
    tail = torch.zeros_like(delta[0])  # A_hat[T] = 0 at the rollout boundary.
    for t in range(len(rewards) - 1, -1, -1):  # t = T - 1, ..., 0
        # Read A_hat[t + 1] from tail and replace it with A_hat[t].
        tail = delta[t] + gamma * trace_decay * continuation[t] * tail
        advantage[t] = tail

    # Raw advantages and critic targets V_old(S_t) + A_hat[t], both (T,).
    return advantage, advantage + values


def rollout_advantages(batch, gamma, trace_decay):
    """Standardize the actor's advantages and keep the critic's targets in reward units."""
    # The batch fields passed to GAE have shape (T,), with T sampled steps.
    advantages, targets = gae(
        batch["rewards"],
        batch["old_value"],
        batch["next_value"],
        batch["terminated"],
        batch["truncated"],
        gamma,
        trace_decay,
    )

    # Center and scale advantages using the full rollout's mean and standard deviation.
    # unbiased=False uses T as the variance denominator.
    standardized = (advantages - advantages.mean()) / (
        advantages.std(unbiased=False) + 1e-8  # Guard against division by zero.
    )
    return standardized, targets  # Both (T,).
