"""Compare ordinary and weighted IS for a fixed target policy.

Both estimators use the same logged complete behavior episodes. State-value
weights start at the current action, action-value weights at the next action.
"""

from pathlib import Path

import numpy as np
from tqdm import tqdm

from dl_utils.classical_rl.dynamic_programming import exact_policy_value
from dl_utils.classical_rl.monte_carlo import run_off_policy_mc
from dl_utils.classical_rl.tabular import random_walk
from dl_utils.filesystem.project_root import infer_project_root
from dl_utils.training.experiment_reporting import create_run, save_report, write_json

PROJECT_ROOT = infer_project_root()
OUTPUT_DIR = PROJECT_ROOT / "output/rl/classical_rl/off_policy_mc_prediction"
NUM_RUNS = 20
NUM_EPISODES = 300
NUM_NONTERMINAL = 5
TARGET_RIGHT_PROBABILITY = 0.7
GAMMA = 0.95
SEED = 42
ALGORITHM_ID = 3020


def main():
    mdp = random_walk(NUM_NONTERMINAL)
    behavior = np.full((mdp.num_states, 2), 0.5)
    target_policy = np.tile(
        [1 - TARGET_RIGHT_PROBABILITY, TARGET_RIGHT_PROBABILITY], (mdp.num_states, 1)
    )
    truth = exact_policy_value(mdp, target_policy, GAMMA)
    output = create_run(
        OUTPUT_DIR,
        {
            "task": "random_walk",
            "num_nonterminal": NUM_NONTERMINAL,
            "num_runs": NUM_RUNS,
            "num_episodes": NUM_EPISODES,
            "gamma": GAMMA,
            "prediction_behavior": behavior,
            "prediction_target": target_policy,
            "prediction_visit_rule": "First visit in forward time; V ratio includes current action",
            "action_value_visit_rule": "First visit to each pair with ratios from the following action",
            "training_episode_limit": None,
            "importance_ratio_clipping": False,
            "seed_recipe": {
                "entropy": SEED,
                "training_id": ALGORITHM_ID,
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
    with tqdm(total=NUM_RUNS, desc="Off-policy MC", unit="run") as progress:
        (
            errors,
            coverage,
            lengths,
            maximum_weights,
            tables,
            logs,
            offsets,
            seeds,
        ) = run_off_policy_mc(
            mdp,
            behavior,
            target_policy,
            truth,
            base_seed=SEED,
            algorithm_id=ALGORITHM_ID,
            gamma=GAMMA,
            num_runs=NUM_RUNS,
            num_episodes=NUM_EPISODES,
            on_run_complete=progress.update,
        )
    np.savez_compressed(
        output / "final_tables.npz", allow_pickle=False, target_truth=truth, **tables
    )
    np.savez_compressed(
        output / "behavior_log.npz",
        allow_pickle=False,
        **{key: np.asarray(value) for key, value in logs.items()},
        offsets=np.asarray(offsets),
        run_index=np.repeat(np.arange(NUM_RUNS), NUM_EPISODES),
        episode_index=np.tile(np.arange(NUM_EPISODES), NUM_RUNS),
    )
    np.savez_compressed(
        output / "episodes.npz",
        allow_pickle=False,
        lengths=lengths,
        maximum_importance_weights=maximum_weights,
        positive_weight_coverage=coverage,
    )
    write_json(output / "seeds.json", seeds)
    report = save_report(
        output,
        errors,
        steps=np.arange(1, NUM_EPISODES + 1),
        xlabel="Complete behavior episodes",
        ylabel="Target-policy value RMSE",
        title="Ordinary and weighted off-policy MC prediction",
        metadata={
            "zero_weight_estimates": "RMSE uses the initial zero until coverage. Final estimates mark undefined entries with NaN.",
            "comparison": "Same complete logged episodes; no clipping",
        },
    )
    write_json(
        output / "protocol.json",
        {
            "status": "complete",
            "training_truncations": 0,
            "undefined_estimates": "Zero denominators at nonterminals give NaN. Terminal values are zero.",
            "all_runs_retained": True,
            "environment_steps_per_run": lengths.sum(axis=1),
        },
    )
    print(output)
    print({name: stats["mean"] for name, stats in report["series"].items()})
    return output


if __name__ == "__main__":
    main()
