"""Monte Carlo REINFORCE and actor-critic updates."""

import numpy as np
import torch

from dl_utils.classical_rl.rl_math import discounted_returns
from dl_utils.deep_rl.sampling import collect_fragment


def train_reinforce_episode(env, seed, actor, optimizer, *, gamma):
    """Sample a complete episode, then update the policy once per visited action."""
    states, actions, rewards, _, _, _ = collect_fragment(
        env, env.reset(seed), actor, max_steps=None
    )
    returns = discounted_returns(rewards, gamma)
    losses = []
    for state, action, return_t in zip(states, actions, returns, strict=True):
        policy = actor.distribution(torch.as_tensor(state))
        loss = -float(return_t) * policy.log_prob(torch.as_tensor(action))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return sum(rewards), len(rewards), losses, []


def train_actor_critic_episode(
    env, seed, actor, value, optimizers, *, gamma, rollout_steps
):
    """Update the actor and critic after at most `rollout_steps` transitions.

    All targets end at the same state, so a five-step fragment gives successive
    states target horizons of 5, 4, 3, 2, and 1 steps. The tail value is zero
    at termination and the critic's estimate at any other fragment boundary.
    """
    critic = value
    observation = env.reset(seed)
    length, score = 0, 0.0
    actor_losses, value_losses = [], []
    while True:
        states, actions, rewards, observation, terminated, truncated = collect_fragment(
            env, observation, actor, max_steps=rollout_steps
        )
        with torch.no_grad():
            tail = (
                0.0 if terminated else critic(torch.as_tensor(observation)[None]).item()
            )
        returns = discounted_returns(rewards, gamma, tail_value=tail)
        batch = torch.as_tensor(np.asarray(states))
        targets = torch.as_tensor(returns, dtype=torch.float32)
        advantage = targets - critic(batch).squeeze(-1)
        log_prob = actor.distribution(batch).log_prob(torch.as_tensor(actions))
        actor_loss = -(advantage.detach() * log_prob).mean()
        value_loss = 0.5 * advantage.square().mean()

        optimizers["actor"].zero_grad()
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), 5.0)
        optimizers["actor"].step()
        optimizers["critic"].zero_grad()
        value_loss.backward()
        torch.nn.utils.clip_grad_norm_(critic.parameters(), 5.0)
        optimizers["critic"].step()

        actor_losses.append(actor_loss.item())
        value_losses.append(value_loss.item())
        length += len(rewards)
        score += sum(rewards)
        if terminated or truncated:
            return score, length, actor_losses, value_losses
