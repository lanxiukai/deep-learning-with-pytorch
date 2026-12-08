"""Generalized advantage estimation and rollout targets."""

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


def rollout_advantages(batch, gamma, trace_decay):
    """Standardize the actor's advantages and keep the critic's targets in reward units."""
    advantages, targets = gae(
        batch["rewards"],
        batch["old_value"],
        batch["next_value"],
        batch["terminated"],
        batch["truncated"],
        gamma,
        trace_decay,
    )
    standardized = (advantages - advantages.mean()) / (
        advantages.std(unbiased=False) + 1e-8
    )
    return standardized, targets
