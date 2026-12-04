"""Compare episodic policy updates on CartPole-v1 with matched episode budgets."""

from collections.abc import Callable
from functools import partial

import torch
from tqdm import trange

from dl_utils.deep_rl.environments import CartPole
from dl_utils.deep_rl.experiment_support import (
    evaluate_greedy_returns,
    reset_experiment_dir,
    save_cartpole_trajectory,
    save_experiment_curve,
    save_policy_losses,
)
from dl_utils.deep_rl.networks import CategoricalActor, ValueNetwork


def make_symmetric_cartpole_actor(hidden_dim):
    """Scale position and pole angle and swap action probabilities for mirrored states."""
    return CategoricalActor(
        CartPole.observation_dim,
        CartPole.num_actions,
        hidden_dim,
        bias=False,
        input_scale=(1 / CartPole.position_limit, 1.0, 1 / CartPole.angle_limit, 1.0),
    )


def make_policy_networks(hidden_dim, actor_lr, value_lr, *, symmetric_actor=False):
    if symmetric_actor:
        actor = make_symmetric_cartpole_actor(hidden_dim)
    else:
        actor = CategoricalActor(
            CartPole.observation_dim, CartPole.num_actions, hidden_dim
        )
    value = ValueNetwork(CartPole.observation_dim, hidden_dim)
    optimizers = {
        "actor": torch.optim.Adam(actor.parameters(), lr=actor_lr),
        "value": torch.optim.Adam(value.parameters(), lr=value_lr),
    }
    return actor, value, optimizers


def run_policy_experiment(
    output,
    methods: dict[str, Callable],
    *,
    seed,
    episodes,
    max_episode_steps,
    gamma,
    evaluation_interval,
    evaluation_seeds,
    title,
):
    torch.set_num_threads(1)
    factory = partial(CartPole, max_episode_steps=max_episode_steps)
    reset_experiment_dir(output)
    milestones = [*range(0, episodes, evaluation_interval), episodes]
    scores, training_returns = {}, {}
    for name, make_trainer in methods.items():
        torch.manual_seed(seed)
        actor, train_episode = make_trainer()
        returns = evaluate_greedy_returns(factory, actor, evaluation_seeds)
        scores[name] = [float(returns.mean())]
        training_returns[name] = []
        actor_losses, value_losses = [], []
        env = factory()
        for episode in trange(1, episodes + 1, desc=name, unit="episode"):
            score, _, actor_batch, value_batch = train_episode(
                env,
                seed * 10000 + episode - 1,
                gamma=gamma,
            )
            training_returns[name].append(score)
            actor_losses.extend(actor_batch)
            value_losses.extend(value_batch)
            if episode in milestones:
                returns = evaluate_greedy_returns(factory, actor, evaluation_seeds)
                scores[name].append(float(returns.mean()))
        folder = output / name
        folder.mkdir()
        save_policy_losses(folder, actor_losses, value_losses, title=name)
        save_cartpole_trajectory(folder, factory(), actor, evaluation_seeds, returns)
        full_scores = (returns == max_episode_steps).sum()
        print(
            f"{name}: final greedy mean return {returns.mean():.2f}, "
            f"{full_scores}/{len(returns)} episodes scored {max_episode_steps}."
        )
    save_experiment_curve(
        output,
        "evaluation",
        milestones,
        scores,
        xlabel="Training episode",
        ylabel="Mean greedy episode return",
        title=title,
    )
    save_experiment_curve(
        output,
        "training",
        range(1, episodes + 1),
        training_returns,
        xlabel="Training episode",
        ylabel="Sampled episode return",
        title=title,
    )
    print(output)
    return output
