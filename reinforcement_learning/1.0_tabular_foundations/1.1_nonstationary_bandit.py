"""Track controlled switching and drifting Bernoulli rewards with epsilon-greedy.

Input: fixed probability schedules and learner constants below. Output: raw
actions/rewards, seeds, learning-policy curves and source snapshots. CPU only;
run with the repository's locked environment, with no external data.
"""

from pathlib import Path

import numpy as np

from dl_utils.classical_rl.bandits import ConstantStepEpsilonGreedy, EpsilonGreedy
from dl_utils.classical_rl.randomness import make_rngs
from dl_utils.filesystem.project_root import infer_project_root
from dl_utils.training.experiment_reporting import create_run, save_report, write_json

PROJECT_ROOT = infer_project_root()
OUTPUT_DIR = PROJECT_ROOT / "output/reinforcement_learning/nonstationary_bandit"
NUM_RUNS = 30
NUM_STEPS = 6000
SWITCH_STEP = 3000
DRIFT_PERIOD = 4000
EPSILON = 0.1
STEP_SIZE = 0.1
SEED = 42


def main():
    if (
        NUM_RUNS < 2
        or NUM_STEPS < 2
        or not 0 < SWITCH_STEP < NUM_STEPS
        or DRIFT_PERIOD < 1
    ):
        raise ValueError(
            "Require independent runs and a switch inside the positive budget."
        )
    # These true means belong to the simulator/evaluator, never to selection.
    switching = np.tile([0.8, 0.2], (NUM_STEPS, 1))
    switching[SWITCH_STEP:] = [0.2, 0.8]
    drifting = np.column_stack(
        (
            0.5 + 0.3 * np.sin(2 * np.pi * np.arange(NUM_STEPS) / DRIFT_PERIOD),
            0.5 - 0.3 * np.sin(2 * np.pi * np.arange(NUM_STEPS) / DRIFT_PERIOD),
        )
    )
    schedules = {"switching": switching, "drifting": drifting}
    output = create_run(
        OUTPUT_DIR,
        {
            "num_runs": NUM_RUNS,
            "num_steps": NUM_STEPS,
            "switch_step": SWITCH_STEP,
            "drift_period": DRIFT_PERIOD,
            "epsilon": EPSILON,
            "step_size": STEP_SIZE,
            "seed": SEED,
            "task": "Two fixed controlled nonstationary Bernoulli schedules",
            "seed_recipe": "PCG64 SeedSequence(seed, spawn_key=(run, 110+2*task+method, stream)); actions=0,rewards=1",
        },
        sources=[
            Path(__file__).resolve().relative_to(PROJECT_ROOT),
            Path("dl_utils/classical_rl/__init__.py"),
            Path("dl_utils/classical_rl/bandits.py"),
            Path("dl_utils/classical_rl/policies.py"),
            Path("dl_utils/classical_rl/randomness.py"),
            Path("dl_utils/training/experiment_reporting.py"),
        ],
        project_root=PROJECT_ROOT,
    )
    raw, seeds, final_states = {}, [], []
    for task_index, (task_name, probabilities) in enumerate(schedules.items()):
        regret_curves, reward_curves, optimal_curves = {}, {}, {}
        raw[f"{task_name}_probabilities"] = probabilities
        for method_index, method in enumerate(("Sample average", "Constant step")):
            actions = np.empty((NUM_RUNS, NUM_STEPS), dtype=np.int64)
            rewards = np.empty_like(actions)
            for run in range(NUM_RUNS):
                action_rng, reward_rng, streams = make_rngs(
                    SEED, run, 110 + 2 * task_index + method_index
                )
                learner = (
                    EpsilonGreedy(2, EPSILON)
                    if method_index == 0
                    else ConstantStepEpsilonGreedy(2, EPSILON, STEP_SIZE)
                )
                for step in range(NUM_STEPS):
                    action = learner.select_action(action_rng)
                    reward = int(reward_rng.random() < probabilities[step, action])
                    learner.update(action, reward)
                    actions[run, step], rewards[run, step] = action, reward
                seeds.append(
                    {
                        "task": task_name,
                        "method": method,
                        "run": run,
                        "streams": streams,
                    }
                )
                final_states.append(
                    {
                        "task": task_name,
                        "method": method,
                        "run": run,
                        "state": learner.state(),
                    }
                )
            selected_means = probabilities[np.arange(NUM_STEPS)[None, :], actions]
            optimal_means = probabilities.max(axis=1)
            regret_curves[method] = np.cumsum(optimal_means - selected_means, axis=1)
            reward_curves[method] = np.cumsum(rewards, axis=1)
            optimal_curves[method] = (selected_means == optimal_means).cumsum(
                axis=1
            ) / np.arange(1, NUM_STEPS + 1)
            raw[f"{task_name}_{method_index}_actions"] = actions
            raw[f"{task_name}_{method_index}_rewards"] = rewards
        for metric, curves, ylabel in (
            ("regret", regret_curves, "Cumulative instantaneous-oracle pseudo-regret"),
            ("reward", reward_curves, "Cumulative realized reward"),
            (
                "optimal_share",
                optimal_curves,
                "Cumulative time-specific optimal-action proportion",
            ),
        ):
            save_report(
                output,
                curves,
                steps=np.arange(1, NUM_STEPS + 1),
                xlabel="Learning pulls",
                ylabel=ylabel,
                title=f"{task_name.capitalize()} Bernoulli task",
                name=f"{task_name}_{metric}",
                metadata={
                    "evaluation": "Online learning with ongoing updates; independent complete runs",
                    "uncertainty": "Descriptive q10/q90 across runs, not confidence intervals",
                    "oracle": "Best current true mean at every pull; no sampled oracle reward",
                },
            )
    np.savez_compressed(output / "trajectories.npz", **raw)
    write_json(output / "seeds.json", seeds)
    write_json(output / "final_states.json", final_states)
    print(output)
    return output


if __name__ == "__main__":
    main()
