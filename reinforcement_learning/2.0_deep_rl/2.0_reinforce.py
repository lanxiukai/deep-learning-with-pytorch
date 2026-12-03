"""Train a CartPole-v1 policy with Monte Carlo returns and per-step SGD."""

from functools import partial

import torch

from dl_utils.deep_rl.environments import CartPole
from dl_utils.deep_rl.networks import CategoricalActor
from dl_utils.deep_rl.policy_experiment import PolicyExperiment, run_policy_experiment
from dl_utils.deep_rl.policy_gradient import train_reinforce_episode
from dl_utils.filesystem.project_root import infer_project_root

OUTPUT_DIR = infer_project_root() / "output/rl/deep_rl/reinforce"
EXPERIMENT = PolicyExperiment()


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
