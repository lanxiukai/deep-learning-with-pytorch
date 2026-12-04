"""Compare one-step and multistep actor-critic updates on CartPole-v1."""

from functools import partial

from dl_utils.deep_rl.environments import CartPole
from dl_utils.deep_rl.policy_experiment import (
    make_policy_networks,
    run_policy_experiment,
)
from dl_utils.deep_rl.policy_gradient import train_actor_critic_episode
from dl_utils.filesystem.project_root import infer_project_root

OUTPUT_DIR = infer_project_root() / "output/rl/deep_rl/actor_critic"
SEED = 7
TRAIN_EPISODES = 300
MAX_EPISODE_STEPS = CartPole.default_max_episode_steps
HIDDEN_DIM = 16
GAMMA = 0.99
ACTOR_LR = 5e-4
VALUE_LR = 1e-2
ROLLOUT_STEPS = 5
EVALUATION_INTERVAL = 25  # Completed training episodes.
EVALUATION_SEEDS = range(900_000, 900_100)


def make_trainer(*, rollout_steps):
    actor, value, optimizers = make_policy_networks(
        HIDDEN_DIM, ACTOR_LR, VALUE_LR, symmetric_actor=True
    )
    return actor, partial(
        train_actor_critic_episode,
        actor=actor,
        value=value,
        optimizers=optimizers,
        rollout_steps=rollout_steps,
    )


def main():
    return run_policy_experiment(
        OUTPUT_DIR,
        {
            "ac_one_step": partial(make_trainer, rollout_steps=1),
            "ac_multistep": partial(make_trainer, rollout_steps=ROLLOUT_STEPS),
        },
        seed=SEED,
        episodes=TRAIN_EPISODES,
        max_episode_steps=MAX_EPISODE_STEPS,
        gamma=GAMMA,
        evaluation_interval=EVALUATION_INTERVAL,
        evaluation_seeds=EVALUATION_SEEDS,
        title="One-step and multistep actor-critic",
    )


if __name__ == "__main__":
    main()
