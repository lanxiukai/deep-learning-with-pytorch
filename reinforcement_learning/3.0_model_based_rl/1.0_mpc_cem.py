"""Run MPC with known dynamics on continuous CartPole.

CEM scores finite action sequences by discounted task return, counting +1
on every transition up to and including physical failure. The controller
executes the final mean sequence's first action and replans from the next
observed state. The optional random policy uses the same evaluation seeds.
"""

import csv

import numpy as np

from dl_utils.deep_rl.environments import ContinuousCartPole
from dl_utils.deep_rl.experiment_support import reset_experiment_dir
from dl_utils.filesystem import infer_project_root
from dl_utils.model_based_rl.planning import (
    CEMConfig,
    KnownCartPoleDynamics,
    PlanResult,
    cem_plan,
    evaluate_planner,
)
from dl_utils.plot.curves import save_metric_comparison

OUTPUT_DIR = infer_project_root() / "output/rl/model_based_rl/mpc_cem"
SEED = 7
EVALUATION_SEEDS = range(900_000, 900_004)
COMPARE_RANDOM = True
CEM = CEMConfig(horizon=50, candidates=96, elites=12, iterations=3)


def _random_plan(_state, rng, /):
    actions = rng.uniform(ContinuousCartPole.action_low, ContinuousCartPole.action_high)
    return PlanResult(actions[None], model_steps=0)


def main():
    dynamics = KnownCartPoleDynamics()

    def mpc(state, rng, /):
        return cem_plan(state, dynamics, rng, config=CEM)

    methods = [("MPC+CEM", mpc, CEM.max_model_steps)]
    if COMPARE_RANDOM:
        methods.append(("Random", _random_plan, 0))

    episodes, means = [], {}
    mean_return_label = "Mean CartPole episode return"
    episode_limit = ContinuousCartPole.default_max_episode_steps
    for method, plan, budget in methods:
        results = evaluate_planner(plan, EVALUATION_SEEDS, seed=SEED, gamma=CEM.gamma)
        episodes.extend(
            {"method": method, **row, "max_model_steps_per_decision": budget}
            for row in results
        )
        steps = sum(row["steps"] for row in results)
        mean_return = float(np.mean([row["return"] for row in results]))
        means[method] = {mean_return_label: mean_return}
        advances = sum(row["model_steps"] for row in results) / steps
        latency_ms = 1000 * sum(row["decision_seconds"] for row in results) / steps
        full_scores = sum(row["return"] == episode_limit for row in results)
        print(
            f"{method}: mean return {mean_return:.2f}, "
            f"{full_scores}/{len(results)} full-score episodes. "
            f"{advances:,.0f} model advances (cap {budget:,}) and "
            f"{latency_ms:.2f} ms per decision."
        )

    reset_experiment_dir(OUTPUT_DIR)
    with (OUTPUT_DIR / "evaluation.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(episodes[0]))
        writer.writeheader()
        writer.writerows(episodes)
    save_metric_comparison(
        means,
        OUTPUT_DIR / "evaluation.png",
        limits={mean_return_label: (0, episode_limit * 1.1)},
    )
    print(OUTPUT_DIR)
    return OUTPUT_DIR


if __name__ == "__main__":
    main()
