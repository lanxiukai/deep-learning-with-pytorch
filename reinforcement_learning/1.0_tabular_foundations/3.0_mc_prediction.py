"""Compare first-visit and every-visit MC prediction on a proper random walk.

Input: fixed uniform policy and complete terminating episodes; constants below.
Output: independent-run RMSE curves, episode budgets, values/counts and seeds.
Prerequisites: locked CPU NumPy/Matplotlib environment; no data or GPU.
"""

from pathlib import Path

import numpy as np
from tqdm import tqdm

from dl_utils.classical_rl.dynamic_programming import exact_policy_value
from dl_utils.classical_rl.monte_carlo import run_mc_prediction
from dl_utils.classical_rl.tabular import random_walk
from dl_utils.filesystem.project_root import infer_project_root
from dl_utils.training.experiment_reporting import create_run, save_report, write_json

PROJECT_ROOT = infer_project_root()
OUTPUT_DIR = PROJECT_ROOT / "output/rl/classical_rl/mc_prediction"
NUM_RUNS = 20
NUM_EPISODES = 300
NUM_NONTERMINAL = 5
GAMMA = 1.0
SEED = 42
ALGORITHM_ID = 3000


def main():
    mdp = random_walk(NUM_NONTERMINAL)
    policy = np.full((mdp.num_states, mdp.num_actions), 1 / mdp.num_actions)
    truth = exact_policy_value(mdp, policy, GAMMA)
    methods = {"first_visit": True, "every_visit": False}
    output = create_run(
        OUTPUT_DIR,
        {
            "task": "random_walk",
            "num_nonterminal": NUM_NONTERMINAL,
            "num_runs": NUM_RUNS,
            "num_episodes": NUM_EPISODES,
            "gamma": GAMMA,
            "policy": policy,
            "paired_episode_data": True,
            "episode_limit": None,
            "seed_recipe": {
                "entropy": SEED,
                "algorithm_id": ALGORITHM_ID,
                "spawn_key": ["run_index", "algorithm_id", "stream_id"],
                "stream_ids": {"actions": 0, "rewards": 1},
            },
        },
        sources=[
            Path(__file__).resolve().relative_to(PROJECT_ROOT),
            Path("dl_utils/classical_rl/monte_carlo.py"),
            Path("dl_utils/classical_rl/tabular.py"),
            Path("dl_utils/classical_rl/dynamic_programming.py"),
            Path("dl_utils/classical_rl/tabular_updates.py"),
            Path("dl_utils/classical_rl/experiment_support.py"),
            Path("dl_utils/training/experiment_reporting.py"),
            Path("dl_utils/filesystem/directories.py"),
        ],
        project_root=PROJECT_ROOT,
    )
    with tqdm(total=NUM_RUNS, desc="MC prediction", unit="run") as progress:
        (errors, lengths, returns, terminal_states, tables, seeds) = run_mc_prediction(
            mdp,
            policy,
            truth,
            methods,
            base_seed=SEED,
            algorithm_id=ALGORITHM_ID,
            gamma=GAMMA,
            num_runs=NUM_RUNS,
            num_episodes=NUM_EPISODES,
            on_run_complete=progress.update,
        )
    np.savez_compressed(
        output / "final_tables.npz",
        allow_pickle=False,
        truth=truth,
        policy=policy,
        **tables,
    )
    np.savez_compressed(
        output / "episodes.npz",
        allow_pickle=False,
        lengths=lengths,
        discounted_returns=returns,
        terminal_states=terminal_states,
        terminated=np.ones_like(lengths, dtype=bool),
        truncated=np.zeros_like(lengths, dtype=bool),
    )
    write_json(output / "seeds.json", seeds)
    report = save_report(
        output,
        errors,
        steps=np.arange(1, NUM_EPISODES + 1),
        xlabel="Complete training episodes",
        ylabel="Nonterminal value RMSE",
        title="First-visit and every-visit MC: shared episodes",
        metadata={
            "unit": "Independent full learning run",
            "within_episode_visits_are_not_independent": True,
        },
    )
    write_json(
        output / "protocol.json",
        {
            "status": "complete",
            "truncations": 0,
            "environment_steps_per_run": lengths.sum(axis=1),
            "selection": "Fixed budget; all runs retained",
        },
    )
    print(output)
    print({name: stats["mean"] for name, stats in report["series"].items()})
    return output


if __name__ == "__main__":
    main()
