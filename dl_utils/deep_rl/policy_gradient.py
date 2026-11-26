"""Collect trajectories and update REINFORCE, one-step AC, and multistep AC."""

import numpy as np
import torch

from dl_utils.classical_rl.tabular_updates import discounted_returns


@torch.no_grad()
def collect_fragment(env, observation, actor, max_steps):
    """Collect under one actor snapshot and keep the actual pre-reset successor."""
    states, actions, rewards = [], [], []
    while True:
        distribution = actor.distribution(torch.as_tensor(observation)[None])
        action = int(distribution.sample().item())
        states.append(observation.copy())
        actions.append(action)
        observation, reward, terminated, truncated, _ = env.step(action)
        rewards.append(reward)
        if terminated or truncated or len(actions) == max_steps:
            return states, actions, rewards, observation, terminated, truncated


def train_policy_gradient_episode(
    env,
    seed,
    method,
    actor,
    value,
    optimizers,
    *,
    gamma,
    rollout_steps,
    value_fit_steps,
):
    """Train on one episode, updating AC after each fragment."""
    max_steps = {
        "reinforce": None,
        "reinforce_baseline": None,
        "ac_one_step": 1,
        "ac_multistep": rollout_steps,
    }[method]
    if max_steps is not None and max_steps < 1:
        raise ValueError("Each AC fragment needs at least one transition.")
    full_episode = max_steps is None
    observation = env.reset(seed)
    length, score = 0, 0.0
    actor_losses, value_losses = [], []
    while True:
        states, actions, rewards, observation, terminated, truncated = collect_fragment(
            env, observation, actor, max_steps
        )
        tail = 0.0
        if not terminated:
            if full_episode:
                raise ValueError("Full-return REINFORCE requires a complete episode.")
            assert value is not None
            with torch.no_grad():
                tail = value(torch.as_tensor(observation)[None]).item()
        targets = discounted_returns(rewards, gamma, tail_value=tail)
        times = torch.arange(length, length + len(rewards))
        length += len(rewards)
        score += sum(rewards)
        batch = torch.as_tensor(np.asarray(states))
        target = torch.as_tensor(targets, dtype=torch.float32)
        with torch.no_grad():
            advantage = target if value is None else target - value(batch).squeeze(-1)
        log_prob = actor.distribution(batch).log_prob(torch.as_tensor(actions))
        losses = -(gamma**times) * advantage * log_prob
        actor_loss = losses.sum() if full_episode else losses.mean()
        optimizers["actor"].zero_grad()
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), 5.0)
        optimizers["actor"].step()
        actor_losses.append(actor_loss.detach().item())

        if value is not None:
            for _ in range(value_fit_steps if full_episode else 1):
                value_loss = 0.5 * (value(batch).squeeze(-1) - target).square().mean()
                optimizers["value"].zero_grad()
                value_loss.backward()
                torch.nn.utils.clip_grad_norm_(value.parameters(), 5.0)
                optimizers["value"].step()
                value_losses.append(value_loss.detach().item())
        if terminated or truncated:
            return score, length, actor_losses, value_losses
