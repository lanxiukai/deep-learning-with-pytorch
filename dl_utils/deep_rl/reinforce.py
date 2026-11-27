"""REINFORCE with full episode returns and an optional learned baseline."""

import torch

from dl_utils.classical_rl.rl_math import discounted_returns
from dl_utils.deep_rl.policy_gradient import update_policy_gradient
from dl_utils.deep_rl.sampling import collect_fragment


def train_reinforce_episode(
    env, seed, actor, value, optimizers, *, gamma, value_fit_steps
):
    states, actions, rewards, _, terminated, _ = collect_fragment(
        env, env.reset(seed), actor, max_steps=None
    )
    if not terminated:
        raise ValueError("Full-return REINFORCE requires a complete episode.")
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
