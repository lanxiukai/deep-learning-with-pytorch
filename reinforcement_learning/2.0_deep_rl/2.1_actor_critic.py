"""Compare one-step and multistep actor-critic updates on CartPole-v1."""

from functools import partial

from dl_utils.deep_rl.environments import CartPole
from dl_utils.deep_rl.policy_experiment import (
    PolicyExperiment,
    make_policy_networks,
    run_policy_experiment,
)
from dl_utils.deep_rl.policy_gradient import train_actor_critic_episode
from dl_utils.filesystem.project_root import infer_project_root

OUTPUT_DIR = infer_project_root() / "output/rl/deep_rl/actor_critic"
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
VALUE_LR = 1e-3
ROLLOUT_STEPS = 5


def make_trainer(settings, *, rollout_steps):
    actor, value, optimizers = make_policy_networks(
        settings.hidden_dim, settings.actor_lr, VALUE_LR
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
        EXPERIMENT,
        {
            "ac_one_step": partial(make_trainer, rollout_steps=1),
            "ac_multistep": partial(make_trainer, rollout_steps=ROLLOUT_STEPS),
        },
        title="One-step and multistep actor–critic",
    )


if __name__ == "__main__":
    main()
