"""Expose maximization bias with noisy successor actions, then compare Double Q.

Input: A chooses left to B (reward 0) or right to terminal (reward 0); B has
ten terminal actions with Normal(-0.1, 1) rewards. Every episode takes 1–2 steps.
Output: left-choice/bias curves, full run data, tables and frozen evaluation.
Prerequisites: locked CPU NumPy/Matplotlib environment; no external data.
"""

from pathlib import Path

import numpy as np
from tqdm import tqdm

from dl_utils.classical_rl.maximization_bias import run_maximization_bias
from dl_utils.filesystem.project_root import infer_project_root
from dl_utils.training.experiment_reporting import create_run, save_report, write_json

PROJECT_ROOT = infer_project_root()
OUTPUT_DIR = PROJECT_ROOT / "output/rl/classical_rl/maximization_bias"
NUM_RUNS = 100
NUM_EPISODES = 300
NUM_NOISY_ACTIONS = 10
NOISY_MEAN = -0.1
NOISY_STD = 1.0
ALPHA = 0.1
EPSILON = 0.1
SEED = 42
EVALUATION_EPISODES = 200
METHOD_IDS = {"q_learning": 4200, "double_q": 4201}


def main():
    output = create_run(
        OUTPUT_DIR,
        {
            "task": "A: left to B or right to terminal; B: noisy terminal actions",
            "num_runs": NUM_RUNS,
            "num_episodes": NUM_EPISODES,
            "num_noisy_actions": NUM_NOISY_ACTIONS,
            "noise_mean": NOISY_MEAN,
            "noise_std": NOISY_STD,
            "alpha": ALPHA,
            "epsilon": EPSILON,
            "gamma": 1.0,
            "evaluation_episodes": EVALUATION_EPISODES,
            "seed_recipe": {
                "entropy": SEED,
                "method_ids": METHOD_IDS,
                "evaluation_id_offset": 10000,
                "spawn_key": ["run_index", "algorithm_id", "stream_id"],
                "stream_ids": {"actions": 0, "rewards": 1},
            },
        },
        sources=[
            Path(__file__).resolve().relative_to(PROJECT_ROOT),
            Path("dl_utils/classical_rl/maximization_bias.py"),
            Path("dl_utils/classical_rl/tabular_updates.py"),
            Path("dl_utils/classical_rl/experiment_support.py"),
            Path("dl_utils/training/experiment_reporting.py"),
            Path("dl_utils/filesystem/directories.py"),
        ],
        project_root=PROJECT_ROOT,
    )
    with tqdm(
        total=NUM_RUNS * len(METHOD_IDS), desc="Maximization bias", unit="run"
    ) as progress:
        (choices, estimates, train_rewards, evaluation, tables, seeds) = (
            run_maximization_bias(
                base_seed=SEED,
                method_ids=METHOD_IDS,
                alpha=ALPHA,
                epsilon=EPSILON,
                num_runs=NUM_RUNS,
                num_episodes=NUM_EPISODES,
                evaluation_episodes=EVALUATION_EPISODES,
                num_noisy_actions=NUM_NOISY_ACTIONS,
                noisy_mean=NOISY_MEAN,
                noisy_std=NOISY_STD,
                on_run_complete=progress.update,
            )
        )
    np.savez_compressed(output / "final_tables.npz", allow_pickle=False, **tables)
    np.savez_compressed(
        output / "episodes.npz",
        allow_pickle=False,
        **{
            f"{name}_{metric}": values[name]
            for name in METHOD_IDS
            for metric, values in (
                ("left_action", choices),
                ("training_reward", train_rewards),
                ("evaluation_reward", evaluation),
            )
        },
    )
    write_json(output / "seeds.json", seeds)
    steps = np.arange(1, NUM_EPISODES + 1)
    save_report(
        output,
        {name: value.cumsum(axis=1) / steps for name, value in choices.items()},
        steps=steps,
        xlabel="Complete training episodes",
        ylabel="Cumulative fraction choosing left at A",
        title="Noisy maximization: left is truly worse",
        name="choices",
    )
    report = save_report(
        output,
        {name: value - NOISY_MEAN for name, value in estimates.items()},
        steps=steps,
        xlabel="Complete training episodes",
        ylabel="Estimated Q(A,left) minus its true -0.1",
        title="Selection and evaluation noise: Q-learning versus Double Q",
        name="bias",
    )
    save_report(
        output,
        {name: value.mean(axis=1)[:, None] for name, value in evaluation.items()},
        steps=np.array([NUM_EPISODES]),
        xlabel="Fixed training budget (episodes)",
        ylabel="Frozen-policy mean reward",
        title="Noisy-choice frozen evaluation with fresh RNG",
        name="evaluation",
    )
    write_json(
        output / "protocol.json",
        {
            "status": "complete",
            "truncations": 0,
            "all_runs_retained": True,
            "environment_steps_per_run": {
                name: NUM_EPISODES + values.sum(axis=1)
                for name, values in choices.items()
            },
            "interpretation": "One noisy teaching MDP, not a general algorithm ranking",
        },
    )
    print(output)
    print({name: stats["mean"] for name, stats in report["series"].items()})
    return output


if __name__ == "__main__":
    main()
