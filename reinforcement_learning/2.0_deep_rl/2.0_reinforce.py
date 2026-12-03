"""Train a CartPole-v1 policy with Monte Carlo returns and per-step SGD."""

from functools import partial

import torch

from dl_utils.deep_rl.environments import CartPole
from dl_utils.deep_rl.networks import CategoricalActor
from dl_utils.deep_rl.policy_experiment import PolicyExperiment, run_policy_experiment
from dl_utils.deep_rl.policy_gradient import train_reinforce_episode
from dl_utils.filesystem.project_root import infer_project_root

OUTPUT_DIR = infer_project_root() / "output/rl/deep_rl/reinforce"
EXPERIMENT = PolicyExperiment(
    seed=7,
    episodes=150,
    max_episode_steps=CartPole.default_max_episode_steps,
    hidden_dim=64,
    gamma=0.98,
    actor_lr=5e-4,
    evaluation_interval=25,  # Completed training episodes.
    evaluation_seeds=range(900_000, 900_100),
)


def make_trainer(settings):
    actor = CategoricalActor(
        CartPole.observation_dim, CartPole.num_actions, settings.hidden_dim
    )
    optimizer = torch.optim.SGD(actor.parameters(), lr=settings.actor_lr)
    return actor, partial(train_reinforce_episode, actor=actor, optimizer=optimizer)


def main():
    return run_policy_experiment(
        OUTPUT_DIR,
        EXPERIMENT,
        {"reinforce": make_trainer},
        title="REINFORCE on CartPole-v1",
    )


if __name__ == "__main__":
    main()
