"""Generalized advantage estimation on a fixed sequence of transitions."""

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
