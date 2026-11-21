"""Gradient boundaries and local target/objective primitives, without loops."""

import copy

import torch


@torch.no_grad()
def dqn_bootstrap(online_next, target_next, *, double):
    if double:
        chosen = online_next.argmax(dim=-1, keepdim=True)
        return target_next.gather(-1, chosen)
    return target_next.max(dim=-1, keepdim=True).values


def make_target(model):
    return copy.deepcopy(model).requires_grad_(False).eval()


@torch.no_grad()
def hard_update(target, source):
    target.load_state_dict(source.state_dict())


@torch.no_grad()
def gae(rewards, values, next_values, terminated, truncated, gamma, trace_decay):
    """Time-first tensors; bootstrap on cutoffs but never recurse across resets."""
    delta = rewards + gamma * (1 - terminated.float()) * next_values - values
    advantage = torch.zeros_like(delta)
    tail = torch.zeros_like(delta[0])
    for time in range(len(rewards) - 1, -1, -1):
        continuation = 1 - torch.maximum(
            terminated[time].float(), truncated[time].float()
        )
        tail = delta[time] + gamma * trace_decay * continuation * tail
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
