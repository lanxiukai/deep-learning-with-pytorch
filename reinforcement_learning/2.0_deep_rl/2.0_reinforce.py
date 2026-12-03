"""Train a CartPole-v1 policy with Monte Carlo returns and per-step SGD."""

from functools import partial

import torch

from dl_utils.deep_rl.environments import CartPole
from dl_utils.deep_rl.networks import CategoricalActor
from dl_utils.deep_rl.policy_experiment import run_policy_experiment
from dl_utils.deep_rl.policy_gradient import train_reinforce_episode
from dl_utils.filesystem.project_root import infer_project_root

OUTPUT_DIR = infer_project_root() / "output/rl/deep_rl/reinforce"
SEED = 7
TRAIN_EPISODES = 150
MAX_EPISODE_STEPS = CartPole.default_max_episode_steps
HIDDEN_DIM = 16
GAMMA = 0.99
ACTOR_LR = 5e-4
EVALUATION_INTERVAL = 25  # Completed training episodes.
EVALUATION_SEEDS = range(900_000, 900_100)


def make_trainer():
    # A bias-free tanh policy swaps left and right probabilities for mirrored states.
    actor = CategoricalActor(
        CartPole.observation_dim,
        CartPole.num_actions,
        HIDDEN_DIM,
        bias=False,
        input_scale=(1 / CartPole.position_limit, 1.0, 1 / CartPole.angle_limit, 1.0),
    )
    optimizer = torch.optim.SGD(actor.parameters(), lr=ACTOR_LR)
    return actor, partial(train_reinforce_episode, actor=actor, optimizer=optimizer)


def main():
    return run_policy_experiment(
        OUTPUT_DIR,
        {"reinforce": make_trainer},
        seed=SEED,
        episodes=TRAIN_EPISODES,
        max_episode_steps=MAX_EPISODE_STEPS,
        gamma=GAMMA,
        evaluation_interval=EVALUATION_INTERVAL,
        evaluation_seeds=EVALUATION_SEEDS,
        title="REINFORCE on CartPole-v1",
    )


if __name__ == "__main__":
    main()
