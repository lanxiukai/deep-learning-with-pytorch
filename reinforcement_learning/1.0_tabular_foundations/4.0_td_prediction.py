"""Online tabular TD(0) prediction against an exactly solved random walk.

Input: fixed uniform policy, alpha/gamma and episode/step budgets below.
Output: independent-run value errors, final tables, actual steps and end flags.
Prerequisites: locked CPU NumPy/Matplotlib environment. Cutoffs bootstrap.
"""

from pathlib import Path

import numpy as np
from tqdm import tqdm

from dl_utils.classical_rl.dynamic_programming import exact_policy_value
from dl_utils.classical_rl.tabular import random_walk
from dl_utils.classical_rl.temporal_difference import run_td_prediction
from dl_utils.filesystem.project_root import infer_project_root
from dl_utils.training.experiment_reporting import create_run, save_report, write_json

PROJECT_ROOT = infer_project_root()
OUTPUT_DIR = PROJECT_ROOT / "output/rl/classical_rl/td_prediction"
NUM_RUNS = 20
NUM_EPISODES = 300
MAX_EPISODE_STEPS = 500
NUM_NONTERMINAL = 5
ALPHA = 0.1
GAMMA = 1.0
SEED = 42
ALGORITHM_ID = 3000  # Same policy and streams as 3.0 MC until a cutoff changes a reset.


def main():
    mdp = random_walk(NUM_NONTERMINAL)
    policy = np.full((mdp.num_states, mdp.num_actions), 1 / mdp.num_actions)
    truth = exact_policy_value(mdp, policy, GAMMA)
    output = create_run(
        OUTPUT_DIR,
        {
            "task": "random_walk",
            "num_nonterminal": NUM_NONTERMINAL,
            "num_runs": NUM_RUNS,
            "num_episodes": NUM_EPISODES,
            "max_episode_steps": MAX_EPISODE_STEPS,
            "alpha": ALPHA,
            "gamma": GAMMA,
            "policy": policy,
            "cutoff_semantics": "Bootstrap true successor, then reset for a new sample episode",
            "seed_recipe": {
                "entropy": SEED,
                "algorithm_id": ALGORITHM_ID,
                "spawn_key": ["run_index", "algorithm_id", "stream_id"],
                "stream_ids": {"actions": 0, "rewards": 1},
            },
        },
        sources=[
            Path(__file__).resolve().relative_to(PROJECT_ROOT),
            Path("dl_utils/classical_rl/temporal_difference.py"),
            Path("dl_utils/classical_rl/prediction.py"),
            Path("dl_utils/classical_rl/tabular_updates.py"),
            Path("dl_utils/classical_rl/tabular.py"),
            Path("dl_utils/classical_rl/dynamic_programming.py"),
            Path("dl_utils/classical_rl/experiment_support.py"),
            Path("dl_utils/training/experiment_reporting.py"),
            Path("dl_utils/filesystem/directories.py"),
        ],
        project_root=PROJECT_ROOT,
    )
    with tqdm(total=NUM_RUNS, desc="TD prediction", unit="run") as progress:
        (
            errors,
            lengths,
            truncated,
            last_states,
            observed_returns,
            final_values,
            final_visits,
            seeds,
        ) = run_td_prediction(
            mdp,
            policy,
            truth,
            base_seed=SEED,
            algorithm_id=ALGORITHM_ID,
            alpha=ALPHA,
            gamma=GAMMA,
            num_runs=NUM_RUNS,
            num_episodes=NUM_EPISODES,
            max_episode_steps=MAX_EPISODE_STEPS,
            on_run_complete=progress.update,
        )
    np.savez_compressed(
        output / "final_tables.npz",
        allow_pickle=False,
        values=final_values,
        visits=final_visits,
        truth=truth,
        policy=policy,
    )
    np.savez_compressed(
        output / "episodes.npz",
        allow_pickle=False,
        lengths=lengths,
        truncated=truncated,
        last_states=last_states,
        observed_discounted_returns=observed_returns,
    )
    write_json(output / "seeds.json", seeds)
    report = save_report(
        output,
        {"td_0": errors},
        steps=np.arange(1, NUM_EPISODES + 1),
        xlabel="Training episodes or capped fragments",
        ylabel="Nonterminal value RMSE",
        title="TD(0) prediction versus the exact policy value",
    )
    write_json(
        output / "protocol.json",
        {
            "status": "complete",
            "truncations": int(truncated.sum()),
            "all_runs_retained": True,
            "environment_steps_per_run": lengths.sum(axis=1),
        },
    )
    print(output)
    print({name: stats["mean"] for name, stats in report["series"].items()})
    return output


if __name__ == "__main__":
    main()
