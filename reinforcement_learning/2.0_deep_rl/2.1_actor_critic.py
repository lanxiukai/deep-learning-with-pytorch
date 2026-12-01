"""Compare one-step and multistep actor–critic updates on a single environment."""

from functools import partial

from dl_utils.deep_rl.policy_experiment import (
    PolicyExperiment,
    PolicyMethod,
    run_policy_experiment,
)
from dl_utils.deep_rl.policy_gradient import train_actor_critic_episode
from dl_utils.filesystem.project_root import infer_project_root

OUTPUT_DIR = infer_project_root() / "output/rl/deep_rl/actor_critic"
EXPERIMENT = PolicyExperiment()
ROLLOUT_STEPS = 5


def main():
    return run_policy_experiment(
        OUTPUT_DIR,
        EXPERIMENT,
        {
            "ac_one_step": PolicyMethod(
                partial(train_actor_critic_episode, rollout_steps=1)
            ),
            "ac_multistep": PolicyMethod(
                partial(train_actor_critic_episode, rollout_steps=ROLLOUT_STEPS)
            ),
        },
        title="One-step and multistep actor–critic",
        options={
            "ac_fragment_steps": ROLLOUT_STEPS,
            "actor_weights": "Weight each fragment advantage by gamma^t from the start of the episode.",
        },
    )


if __name__ == "__main__":
    main()
