"""Compare episodic policy updates on CartPole-v1 with matched episode budgets."""

from collections.abc import Callable
from dataclasses import dataclass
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


@dataclass(frozen=True)
class PolicyExperiment:
    seed: int = 7
    episodes: int = 150
    evaluation_interval: int = 25  # Complete training episodes.
    evaluation_seeds: range = range(900_000, 900_100)
    max_episode_steps: int = CartPole.default_max_episode_steps
    hidden_dim: int = 64
    gamma: float = 0.98
    actor_lr: float = 5e-4
    value_lr: float = 1e-3


def make_policy_networks(hidden_dim, actor_lr, value_lr):
    actor = CategoricalActor(CartPole.observation_dim, CartPole.num_actions, hidden_dim)
    value = ValueNetwork(CartPole.observation_dim, hidden_dim)
    optimizers = {
        "actor": torch.optim.Adam(actor.parameters(), lr=actor_lr),
        "value": torch.optim.Adam(value.parameters(), lr=value_lr),
    }
    return actor, value, optimizers


def run_policy_experiment(
    output, settings: PolicyExperiment, methods: dict[str, Callable], *, title
):
    torch.set_num_threads(1)
    factory = partial(CartPole, max_episode_steps=settings.max_episode_steps)
    reset_experiment_dir(output)
    milestones = [
        *range(0, settings.episodes, settings.evaluation_interval),
        settings.episodes,
    ]
    scores, training_returns = {}, {}
    for name, make_trainer in methods.items():
        torch.manual_seed(settings.seed)
        actor, train_episode = make_trainer(settings)
        returns = evaluate_greedy_returns(factory, actor, settings.evaluation_seeds)
        scores[name] = [float(returns.mean())]
        training_returns[name] = []
        actor_losses, value_losses = [], []
        env = factory()
        for episode in trange(1, settings.episodes + 1, desc=name, unit="episode"):
            score, _, actor_batch, value_batch = train_episode(
                env,
                settings.seed * 10000 + episode - 1,
                gamma=settings.gamma,
            )
            training_returns[name].append(score)
            actor_losses.extend(actor_batch)
            value_losses.extend(value_batch)
            if episode in milestones:
                returns = evaluate_greedy_returns(
                    factory, actor, settings.evaluation_seeds
                )
                scores[name].append(float(returns.mean()))
        folder = output / name
        folder.mkdir()
        save_policy_losses(folder, actor_losses, value_losses, title=name)
        save_cartpole_trajectory(
            folder, factory(), actor, settings.evaluation_seeds, returns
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
        range(1, settings.episodes + 1),
        training_returns,
        xlabel="Training episode",
        ylabel="Sampled episode return",
        title=title,
    )
    print(output)
    return output
