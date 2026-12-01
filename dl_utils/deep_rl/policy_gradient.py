"""REINFORCE and one-step or multistep actor–critic with shared policy updates."""

import numpy as np
import torch

from dl_utils.classical_rl.rl_math import discounted_returns
from dl_utils.deep_rl.sampling import collect_fragment


def update_policy_gradient(
    actor,
    value,
    optimizers,
    states,
    actions,
    targets,
    *,
    gamma,
    start_time,
    reduce_loss,
    value_fit_steps,
):
    """Weight sampled log probabilities with advantages from the pre-update critic."""
    batch = torch.as_tensor(np.asarray(states))
    target = torch.as_tensor(targets, dtype=torch.float32)
    with torch.no_grad():
        advantage = target if value is None else target - value(batch).squeeze(-1)
    log_prob = actor.distribution(batch).log_prob(torch.as_tensor(actions))
    times = torch.arange(start_time, start_time + len(actions))
    actor_loss = reduce_loss(-(gamma**times) * advantage * log_prob)
    optimizers["actor"].zero_grad()
    actor_loss.backward()
    torch.nn.utils.clip_grad_norm_(actor.parameters(), 5.0)
    optimizers["actor"].step()

    value_losses = []
    if value is not None:
        for _ in range(value_fit_steps):
            loss = 0.5 * (value(batch).squeeze(-1) - target).square().mean()
            optimizers["value"].zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(value.parameters(), 5.0)
            optimizers["value"].step()
            value_losses.append(loss.detach().item())
    return actor_loss.detach().item(), value_losses


def train_reinforce_episode(
    env, seed, actor, value, optimizers, *, gamma, value_fit_steps
):
    """Take one policy step using capped episode returns and an optional baseline."""
    states, actions, rewards, _, _, _ = collect_fragment(
        env, env.reset(seed), actor, max_steps=None
    )
    # A physical failure or the time limit completes the capped score, so the
    # Monte Carlo return uses only the rewards collected within that episode.
    returns = discounted_returns(rewards, gamma)
    actor_loss, value_losses = update_policy_gradient(
        actor,
        value,
        optimizers,
        states,
        actions,
        returns,
        gamma=gamma,
        start_time=0,
        reduce_loss=torch.sum,
        value_fit_steps=value_fit_steps,
    )
    return sum(rewards), len(rewards), [actor_loss], value_losses


def train_actor_critic_episode(
    env, seed, actor, value, optimizers, *, gamma, rollout_steps
):
    """Update after each fragment, bootstrapping at nonterminal endpoints."""
    if rollout_steps < 1:
        raise ValueError("Each AC fragment needs at least one transition.")
    observation = env.reset(seed)
    length, score = 0, 0.0
    actor_losses, value_losses = [], []
    while True:
        states, actions, rewards, observation, terminated, truncated = collect_fragment(
            env, observation, actor, max_steps=rollout_steps
        )
        with torch.no_grad():
            tail = (
                0.0 if terminated else value(torch.as_tensor(observation)[None]).item()
            )
        returns = discounted_returns(rewards, gamma, tail_value=tail)
        actor_loss, critic_losses = update_policy_gradient(
            actor,
            value,
            optimizers,
            states,
            actions,
            returns,
            gamma=gamma,
            start_time=length,
            reduce_loss=torch.mean,
            value_fit_steps=1,
        )
        actor_losses.append(actor_loss)
        value_losses.extend(critic_losses)
        length += len(rewards)
        score += sum(rewards)
        if terminated or truncated:
            return score, length, actor_losses, value_losses
