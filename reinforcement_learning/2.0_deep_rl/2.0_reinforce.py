"""Compare full-return REINFORCE with and without a learned state-value baseline."""

from functools import partial

from dl_utils.deep_rl.policy_experiment import (
    PolicyExperiment,
    PolicyMethod,
    run_policy_experiment,
)
from dl_utils.deep_rl.policy_gradient import train_reinforce_episode
from dl_utils.filesystem.project_root import infer_project_root

OUTPUT_DIR = infer_project_root() / "output/rl/deep_rl/reinforce"
EXPERIMENT = PolicyExperiment()
VALUE_FIT_STEPS = 5


def main():
    train = partial(train_reinforce_episode, value_fit_steps=VALUE_FIT_STEPS)
    return run_policy_experiment(
        OUTPUT_DIR,
        EXPERIMENT,
        {
            "reinforce": PolicyMethod(train, use_value=False),
            "reinforce_baseline": PolicyMethod(train),
        },
        title="REINFORCE with and without a learned baseline",
        options={
            "value_fit_steps": VALUE_FIT_STEPS,
            "actor_weights": "Discount each full return by gamma^t after subtracting the optional pre-update baseline.",
        },
    )


if __name__ == "__main__":
    main()
