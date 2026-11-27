"""One-step and multistep actor–critic with a bootstrapped return per fragment."""

import torch

from dl_utils.classical_rl.rl_math import discounted_returns
from dl_utils.deep_rl.policy_gradient import update_policy_gradient
from dl_utils.deep_rl.sampling import collect_fragment


def train_actor_critic_episode(
    env, seed, actor, value, optimizers, *, gamma, rollout_steps
):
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
