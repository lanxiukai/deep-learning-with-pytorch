"""Learn epsilon-soft first-visit MC control, then evaluate a frozen greedy policy.

Input: proper random walk; one behavior-policy snapshot per complete episode.
Output: training returns, fresh-RNG frozen evaluation, final Q/counts and seeds.
Prerequisites: locked CPU NumPy/Matplotlib environment; no external data.
"""

from pathlib import Path

import numpy as np
from tqdm import tqdm

from dl_utils.classical_rl.monte_carlo import run_mc_control
from dl_utils.classical_rl.tabular import random_walk
from dl_utils.filesystem.project_root import infer_project_root
from dl_utils.training.experiment_reporting import create_run, save_report, write_json

PROJECT_ROOT = infer_project_root()
OUTPUT_DIR = PROJECT_ROOT / "output/rl/classical_rl/mc_control"
NUM_RUNS = 20
NUM_EPISODES = 300
NUM_NONTERMINAL = 7
GAMMA = 0.95
EPSILON = 0.2
SEED = 42
ALGORITHM_ID = 3010
EVALUATION_EPISODES = 50
EVALUATION_MAX_STEPS = 300


def main():
    mdp = random_walk(NUM_NONTERMINAL)
    output = create_run(
        OUTPUT_DIR,
        {
            "task": "random_walk",
            "num_nonterminal": NUM_NONTERMINAL,
            "num_runs": NUM_RUNS,
            "num_episodes": NUM_EPISODES,
            "gamma": GAMMA,
            "epsilon": EPSILON,
            "first_visit_state_action": True,
            "training_episode_limit": None,
            "evaluation_episodes": EVALUATION_EPISODES,
            "evaluation_max_steps": EVALUATION_MAX_STEPS,
            "seed_recipe": {
                "entropy": SEED,
                "training_id": ALGORITHM_ID,
                "evaluation_id": ALGORITHM_ID + 10000,
                "spawn_key": ["run_index", "algorithm_id", "stream_id"],
                "stream_ids": {"actions": 0, "rewards": 1},
            },
        },
        sources=[
            Path(__file__).resolve().relative_to(PROJECT_ROOT),
            Path("dl_utils/classical_rl/monte_carlo.py"),
            Path("dl_utils/classical_rl/prediction.py"),
            Path("dl_utils/classical_rl/tabular.py"),
            Path("dl_utils/classical_rl/dynamic_programming.py"),
            Path("dl_utils/classical_rl/tabular_updates.py"),
            Path("dl_utils/classical_rl/experiment_support.py"),
            Path("dl_utils/training/experiment_reporting.py"),
            Path("dl_utils/filesystem/directories.py"),
        ],
        project_root=PROJECT_ROOT,
    )
    with tqdm(total=NUM_RUNS, desc="MC control", unit="run") as progress:
        (
            training_returns,
            lengths,
            evaluation,
            evaluation_truncated,
            evaluation_lengths,
            exact_scores,
            final_q,
            final_counts,
            final_policies,
            seeds,
        ) = run_mc_control(
            mdp,
            base_seed=SEED,
            algorithm_id=ALGORITHM_ID,
            gamma=GAMMA,
            epsilon=EPSILON,
            num_runs=NUM_RUNS,
            num_episodes=NUM_EPISODES,
            evaluation_episodes=EVALUATION_EPISODES,
            evaluation_max_steps=EVALUATION_MAX_STEPS,
            on_run_complete=progress.update,
        )
    np.savez_compressed(
        output / "final_tables.npz",
        allow_pickle=False,
        q=final_q,
        counts=final_counts,
        greedy_policies=final_policies,
        exact_greedy_start_values=exact_scores,
    )
    np.savez_compressed(
        output / "episodes.npz",
        allow_pickle=False,
        training_lengths=lengths,
        evaluation_returns=evaluation,
        evaluation_lengths=evaluation_lengths,
        evaluation_truncated=evaluation_truncated,
    )
    write_json(output / "seeds.json", seeds)
    save_report(
        output,
        {"epsilon_soft_mc": training_returns},
        steps=np.arange(1, NUM_EPISODES + 1),
        xlabel="Complete training episodes",
        ylabel="Discounted observed return",
        title="Epsilon-soft first-visit MC control",
        name="training",
    )
    report = save_report(
        output,
        {
            "sampled_greedy": evaluation.mean(axis=1)[:, None],
            "exact_greedy": np.asarray(exact_scores)[:, None],
        },
        steps=np.array([NUM_EPISODES]),
        xlabel="Fixed training budget (episodes)",
        ylabel="Frozen greedy start value",
        title="MC control: frozen evaluation with fresh random streams",
        name="evaluation",
        metadata={
            "evaluation_unit": "Mean of fresh episodes per independent training run",
            "cutoff_returns_are_observed_prefixes": True,
        },
    )
    write_json(
        output / "protocol.json",
        {
            "status": "complete",
            "training_truncations": 0,
            "first_visit_updates_per_run": np.asarray(final_counts).sum(axis=(1, 2)),
            "state_action_coverage_per_run": (
                np.asarray(final_counts)[:, ~mdp.terminal] > 0
            ).mean(axis=(1, 2)),
            "evaluation_truncations": int(evaluation_truncated.sum()),
            "environment_steps_per_run": lengths.sum(axis=1),
            "all_runs_retained": True,
        },
    )
    print(output)
    print({name: stats["mean"] for name, stats in report["series"].items()})
    return output


if __name__ == "__main__":
    main()
