"""Training and reporting helpers for discrete policy experiments."""

import argparse
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial

import torch
from tqdm import trange

from dl_utils.deep_rl.environments import CartPole, LunarLander
from dl_utils.deep_rl.experiment_support import (
    evaluate_greedy_returns,
    reset_experiment_dir,
    save_cartpole_trajectory,
    save_experiment_curve,
    save_lander_trajectory,
    save_policy_losses,
)
from dl_utils.deep_rl.networks import CategoricalActor, ValueNetwork


@dataclass(frozen=True)
class RolloutTask:
    """Matched network, rollout and evaluation settings for TRPO and PPO."""

    env: type[LunarLander | CartPole]
    num_rollouts: int
    rollout_steps: int
    epochs: int
    gamma: float
    evaluation_interval: int
    ppo_target_kl: float
    ppo_clip_ratio: float
    seed: int = 7
    hidden_dim: int = 64
    trace_decay: float = 0.95
    minibatch_size: int = 64
    value_lr: float = 1e-3
    evaluation_seeds: range = range(900_000, 900_100)

    @property
    def milestones(self):
        return [
            *range(0, self.num_rollouts, self.evaluation_interval),
            self.num_rollouts,
        ]

    def seeds_for(self, rollout):
        """Use 20 fixed starts for progress checks and the full set at the end."""
        if rollout == self.num_rollouts:
            return self.evaluation_seeds
        return self.evaluation_seeds[:20]

    def make_networks(self, *, actor_lr=None):
        return make_policy_networks(self.env, self.hidden_dim, actor_lr, self.value_lr)


LUNAR_LANDER = RolloutTask(
    LunarLander,
    num_rollouts=200,
    rollout_steps=1024,
    epochs=8,
    gamma=0.99,
    evaluation_interval=40,
    ppo_target_kl=0.006,
    ppo_clip_ratio=0.1,
)
CARTPOLE = RolloutTask(
    CartPole,
    num_rollouts=40,
    rollout_steps=256,
    epochs=4,
    gamma=0.98,
    evaluation_interval=5,
    ppo_target_kl=0.003,
    ppo_clip_ratio=0.2,
)


def parse_rollout_task():
    parser = argparse.ArgumentParser(
        description="Train a discrete policy on LunarLander-v3."
    )
    parser.add_argument(
        "--cartpole",
        action="store_true",
        help="Run the smaller CartPole-v1 experiment.",
    )
    return CARTPOLE if parser.parse_args().cartpole else LUNAR_LANDER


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


def save_rollout_curves(output, task, scores, training_returns, *, title):
    """Compare greedy returns by interaction budget and sampled returns by episode."""
    save_experiment_curve(
        output,
        "evaluation",
        [n * task.rollout_steps for n in task.milestones],
        scores,
        xlabel="Training environment steps",
        ylabel="Mean greedy episode return",
        title=title,
    )
    save_training_returns(output, training_returns, title=title)


def save_greedy_episode(output, env, actor, evaluation_seeds, returns, *, label):
    """Replay the best episode from the final evaluation."""
    output.mkdir(parents=True, exist_ok=True)
    if isinstance(env, LunarLander):
        save_lander_trajectory(output, env, actor, evaluation_seeds, returns)
        summary = f"best {returns.max():.2f}"
    else:
        save_cartpole_trajectory(output, env, actor, evaluation_seeds, returns)
        full_scores = (returns == env.max_episode_steps).sum()
        summary = (
            f"{full_scores}/{len(returns)} episodes scored {env.max_episode_steps}"
        )
    print(f"{label}: final greedy mean return {returns.mean():.2f}, {summary}.")


def make_symmetric_cartpole_actor(hidden_dim):
    """Scale position and pole angle and swap action probabilities for mirrored states."""
    return CategoricalActor(
        CartPole.observation_dim,
        CartPole.num_actions,
        hidden_dim,
        bias=False,
        input_scale=CartPole.observation_scale,
    )


def make_policy_networks(
    env: type[LunarLander | CartPole], hidden_dim, actor_lr, value_lr
):
    """Build separate networks. TRPO updates its actor by line search."""
    if issubclass(env, CartPole):
        actor = make_symmetric_cartpole_actor(hidden_dim)
    else:
        actor = CategoricalActor(env.observation_dim, env.num_actions, hidden_dim)
    critic = ValueNetwork(env.observation_dim, hidden_dim)
    optimizers = {"critic": torch.optim.Adam(critic.parameters(), lr=value_lr)}
    if actor_lr is not None:
        optimizers["actor"] = torch.optim.Adam(actor.parameters(), lr=actor_lr)
    return actor, critic, optimizers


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
        save_policy_losses(output / name, actor_losses, value_losses, title=name)
        save_greedy_episode(
            output / name, factory(), actor, evaluation_seeds, returns, label=name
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
