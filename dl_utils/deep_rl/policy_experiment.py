"""Training and reporting helpers for CartPole policy experiments."""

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


class RolloutEpisodeReturns:
    """Accumulate complete sampled episode returns across rollout boundaries."""

    def __init__(self):
        self.completed: list[float] = []
        self._current = 0.0

    def add(self, batch):
        ended = batch["terminated"].bool() | batch["truncated"].bool()
        for reward, done in zip(batch["rewards"].tolist(), ended.tolist(), strict=True):
            self._current += reward
            if done:
                self.completed.append(self._current)
                self._current = 0.0


def save_training_returns(output, returns, *, title):
    """Align by completed episode number; NaN marks a missing episode."""
    count = max(map(len, returns.values()))
    curves = {
        method: scores + [float("nan")] * (count - len(scores))
        for method, scores in returns.items()
    }
    save_experiment_curve(
        output,
        "training",
        range(1, count + 1),
        curves,
        xlabel="Training episode",
        ylabel="Sampled episode return",
        title=title,
    )


def save_policy_results(
    output, env, actor, evaluation_seeds, returns, actor_losses, value_losses, *, label
):
    """Save update losses and the best final greedy episode for one method."""
    output.mkdir(parents=True, exist_ok=True)
    save_policy_losses(output, actor_losses, value_losses, title=label)
    save_cartpole_trajectory(output, env, actor, evaluation_seeds, returns)
    full_scores = (returns == env.max_episode_steps).sum()
    print(
        f"{label}: final greedy mean return {returns.mean():.2f}, "
        f"{full_scores}/{len(returns)} episodes scored {env.max_episode_steps}."
    )


def make_symmetric_cartpole_actor(hidden_dim):
    """Scale position and pole angle and swap action probabilities for mirrored states."""
    return CategoricalActor(
        CartPole.observation_dim,
        CartPole.num_actions,
        hidden_dim,
        bias=False,
        input_scale=CartPole.observation_scale,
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
        save_policy_results(
            output / name,
            factory(),
            actor,
            evaluation_seeds,
            returns,
            actor_losses,
            value_losses,
            label=name,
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
    save_training_returns(output, training_returns, title=title)
    print(output)
    return output
