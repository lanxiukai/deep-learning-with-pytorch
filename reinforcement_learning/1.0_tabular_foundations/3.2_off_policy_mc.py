"""Fixed-policy MC prediction, plus optional reverse weighted MC control.

Current reading at a9023af: 7.2d-mc-td.md sections 5.1–5.2 keep basic
ordinary/weighted fixed-policy prediction. Reverse MC control is a retained
extension, with its historical formula reference at 16ff2bc, section 5.3.
Both existing experiments remain available with their distinct targets.

Input: complete random-walk episodes from a fixed covering uniform behavior.
Output: prediction errors, importance coverage, frozen control evaluation and
recorded behavior probabilities, trajectories, final tables and exact seeds.
Prerequisites: locked CPU environment; no dataset. No importance clipping.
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
OUTPUT_DIR = PROJECT_ROOT / "output/rl/classical_rl/off_policy_mc"
NUM_RUNS = 20
NUM_EPISODES = 300
NUM_NONTERMINAL = 5
TARGET_RIGHT_PROBABILITY = 0.7
GAMMA = 0.95
SEED = 42
ALGORITHM_ID = 3020
EVALUATION_EPISODES = 50
EVALUATION_MAX_STEPS = 200
THEORY_COMMIT = "a9023afa71ebca097dffabf786d770534a16848c"
HISTORICAL_THEORY_COMMIT = "16ff2bc193f898af62d9cc438a9a2a17cc1bb4bc"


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
            "control_target": "Deterministic greedy, lowest-index exact tie; Q weight begins at following action",
            "training_episode_limit": None,
            "importance_ratio_clipping": False,
            "evaluation_episodes": EVALUATION_EPISODES,
            "evaluation_max_steps": EVALUATION_MAX_STEPS,
            "theory_commit": THEORY_COMMIT,
            "theory_sections": "7.2d-mc-td.md sections 5.1–5.2: ordinary/weighted prediction",
            "historical_theory_commit": HISTORICAL_THEORY_COMMIT,
            "historical_theory_sections": "7.2d-mc-td.md section 5.3: reverse MC control",
            "historical_theory_reference_role": "Historical formula reference for the retained control extension; not a curriculum task",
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
            evaluation,
            eval_truncated,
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
            evaluation_episodes=EVALUATION_EPISODES,
            evaluation_max_steps=EVALUATION_MAX_STEPS,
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
        evaluation_returns=evaluation,
        evaluation_truncated=eval_truncated,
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
            "zero_weight_estimates": "Initialized zero until positive weight; coverage saved separately",
            "comparison": "Same complete logged episodes; no clipping",
        },
    )
    save_report(
        output,
        {"weighted_mc_control": evaluation.mean(axis=1)[:, None]},
        steps=np.array([NUM_EPISODES]),
        xlabel="Fixed training budget (episodes)",
        ylabel="Frozen greedy discounted return",
        title="Weighted off-policy MC control: fresh-RNG evaluation",
        name="evaluation",
    )
    write_json(
        output / "protocol.json",
        {
            "status": "complete",
            "theory_commit": THEORY_COMMIT,
            "theory_sections": "7.2d-mc-td.md sections 5.1–5.2: ordinary/weighted prediction",
            "historical_theory_commit": HISTORICAL_THEORY_COMMIT,
            "historical_theory_sections": "7.2d-mc-td.md section 5.3: reverse MC control",
            "historical_theory_reference_role": "Historical formula reference for the retained control extension; not a curriculum task",
            "training_truncations": 0,
            "evaluation_truncations": int(eval_truncated.sum()),
            "all_runs_retained": True,
            "environment_steps_per_run": lengths.sum(axis=1),
        },
    )
    print(output)
    print({name: stats["mean"] for name, stats in report["series"].items()})
    return output


if __name__ == "__main__":
    main()
