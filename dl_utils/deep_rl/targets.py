"""Gradient boundaries and local target/objective primitives, without loops."""

import copy
from contextlib import contextmanager

import torch


@torch.no_grad()
def dqn_bootstrap(online_next, target_next, *, double):
    if double:
        chosen = online_next.argmax(dim=-1, keepdim=True)
        return target_next.gather(-1, chosen)
    return target_next.max(dim=-1, keepdim=True).values


@torch.no_grad()
def td3_smoothed_action(target_action, normalized_noise, scale, low, high, noise_clip):
    noise = normalized_noise.clamp(-noise_clip, noise_clip) * scale
    return torch.maximum(torch.minimum(target_action + noise, high), low)


def sac_bootstrap(q1, q2, log_prob, alpha):
    if q1.shape != q2.shape or q1.shape != log_prob.shape:
        raise ValueError(
            "Joint SAC log density and Q values must have identical scalar shapes."
        )
    return torch.minimum(q1, q2) - alpha * log_prob


def make_target(model):
    return copy.deepcopy(model).requires_grad_(False).eval()


@torch.no_grad()
def hard_update(target, source):
    target.load_state_dict(source.state_dict())


@torch.no_grad()
def soft_update(target, source, tau):
    if not 0 < tau <= 1:
        raise ValueError("tau must lie in (0,1].")
    for target_parameter, parameter in zip(
        target.parameters(), source.parameters(), strict=True
    ):
        target_parameter.lerp_(parameter, tau)
    for target_buffer, buffer in zip(target.buffers(), source.buffers(), strict=True):
        target_buffer.copy_(buffer)


@contextmanager
def frozen_parameters(model):
    parameters = list(model.parameters())
    flags = [parameter.requires_grad for parameter in parameters]
    try:
        for parameter in parameters:
            parameter.requires_grad_(False)
        yield
    finally:
        for parameter, flag in zip(parameters, flags):
            parameter.requires_grad_(flag)


@torch.no_grad()
def gae(rewards, values, next_values, terminated, truncated, gamma, trace_decay):
    """Time-first tensors; bootstrap on cutoffs but never recurse across resets."""
    if not 0 <= gamma <= 1 or not 0 <= trace_decay <= 1:
        raise ValueError("gamma and trace_decay must lie in [0,1].")
    if not all(
        value.shape == rewards.shape
        for value in (values, next_values, terminated, truncated)
    ):
        raise ValueError("All GAE tensors must have the same time-first shape.")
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


def ppo_unclipped_objective(log_prob, old_log_prob, advantage):
    """Ordinary ratio surrogate with the same frozen data as PPO-Clip."""
    if log_prob.shape != old_log_prob.shape or log_prob.shape != advantage.shape:
        raise ValueError(
            "PPO log probabilities and advantages must have identical shapes."
        )
    return (log_prob - old_log_prob.detach()).exp() * advantage.detach()


def ppo_clipped_objective(log_prob, old_log_prob, advantage, clip_ratio):
    if log_prob.shape != old_log_prob.shape or log_prob.shape != advantage.shape:
        raise ValueError(
            "PPO log probabilities and advantages must have identical shapes."
        )
    ratio = (log_prob - old_log_prob.detach()).exp()
    return torch.minimum(
        ratio * advantage.detach(),
        ratio.clamp(1 - clip_ratio, 1 + clip_ratio) * advantage.detach(),
    )
