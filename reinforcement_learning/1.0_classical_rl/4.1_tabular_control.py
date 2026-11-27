"""Compare Sarsa, Expected Sarsa and online off-policy Q-learning on cliff walking.

All three use epsilon-greedy behavior and update after each environment step.
Sarsa bootstraps from the next sampled action, Expected Sarsa averages over
the behavior policy, and Q-learning takes the largest successor action value.
"""

import numpy as np
from tqdm import tqdm

from dl_utils.classical_rl.tabular import cliff_walking
from dl_utils.classical_rl.temporal_difference import (
    expected_sarsa_target,
    run_tabular_control,
    sarsa_target,
)
from dl_utils.filesystem.project_root import infer_project_root
from dl_utils.training.experiment_reporting import create_run, save_report, write_json

PROJECT_ROOT = infer_project_root()
OUTPUT_DIR = PROJECT_ROOT / "output/rl/classical_rl/tabular_control"
NUM_RUNS = 20
NUM_EPISODES = 300
MAX_EPISODE_STEPS = 500
ROWS, COLS = 4, 12
ALPHA = 0.5
GAMMA = 1.0
EPSILON = 0.1
SEED = 42
EVALUATION_EPISODES = 30
EVALUATION_MAX_STEPS = 200
METHOD_IDS = {"sarsa": 4100, "expected_sarsa": 4101, "q_learning": 4102}


def main():
    mdp = cliff_walking(ROWS, COLS)
    settings = {
        "alpha": ALPHA,
        "gamma": GAMMA,
        "epsilon": EPSILON,
        "num_runs": NUM_RUNS,
        "num_episodes": NUM_EPISODES,
        "max_episode_steps": MAX_EPISODE_STEPS,
        "evaluation_episodes": EVALUATION_EPISODES,
        "evaluation_max_steps": EVALUATION_MAX_STEPS,
    }
    output = create_run(
        OUTPUT_DIR,
        {
            **settings,
            "task": "cliff_walking",
            "rows": ROWS,
            "cols": COLS,
            "cliff_semantics": "Cliff contact costs 100 and play continues from the start. Other steps cost 1.",
            "budget_comparison": "Runs share episode caps and record actual environment steps.",
            "seed_recipe": {
                "entropy": SEED,
                "method_ids": METHOD_IDS,
                "evaluation_id_offset": 10000,
                "spawn_key": ["run_index", "algorithm_id", "stream_id"],
                "stream_ids": {"actions": 0, "rewards": 1},
            },
        },
        project_root=PROJECT_ROOT,
    )
    reward, next_action = -1.0, 0
    next_values = np.array([1.0, 3.0])
    write_json(
        output / "fixed_targets.json",
        {
            "reward": reward,
            "next_values": next_values,
            "sampled_next_action": next_action,
            "sarsa": sarsa_target(reward, GAMMA, next_values, next_action),
            "expected_sarsa": expected_sarsa_target(
                reward, GAMMA, next_values, EPSILON
            ),
            "q_learning": reward + GAMMA * next_values.max(),
        },
    )
    title = "One-step tabular control"
    with tqdm(total=NUM_RUNS * len(METHOD_IDS), desc=title, unit="run") as progress:
        (
            returns,
            lengths,
            truncations,
            last_states,
            evaluation,
            eval_truncated,
            tables,
            seeds,
        ) = run_tabular_control(
            mdp,
            base_seed=SEED,
            method_ids=METHOD_IDS,
            on_run_complete=progress.update,
            **settings,
        )
    np.savez_compressed(output / "final_tables.npz", allow_pickle=False, **tables)
    episode_arrays = {}
    for method in METHOD_IDS:
        for label, source in (
            ("lengths", lengths),
            ("truncated", truncations),
            ("last_states", last_states),
            ("evaluation_returns", evaluation),
            ("evaluation_truncated", eval_truncated),
        ):
            episode_arrays[f"{method}_{label}"] = source[method]
    np.savez_compressed(output / "episodes.npz", allow_pickle=False, **episode_arrays)
    write_json(output / "seeds.json", seeds)
    save_report(
        output,
        returns,
        steps=np.arange(1, NUM_EPISODES + 1),
        xlabel="Training episodes or capped fragments",
        ylabel="Undiscounted observed reward (prefix at cutoff)",
        title=f"{title} training returns",
        name="training",
    )
    save_report(
        output,
        {name: values.cumsum(axis=1) for name, values in lengths.items()},
        steps=np.arange(1, NUM_EPISODES + 1),
        xlabel="Training episodes or capped fragments",
        ylabel="Actual environment transitions",
        title=f"{title} training interactions",
        name="interactions",
    )
    report = save_report(
        output,
        {name: values.mean(axis=1)[:, None] for name, values in evaluation.items()},
        steps=np.array([NUM_EPISODES]),
        xlabel="Fixed training budget (episodes)",
        ylabel="Mean frozen greedy reward (prefix at cutoff)",
        title=f"{title} frozen greedy evaluation",
        name="evaluation",
    )
    write_json(
        output / "protocol.json",
        {
            "status": "complete",
            "all_runs_retained": True,
            "training_truncations": {
                name: int(values.sum()) for name, values in truncations.items()
            },
            "evaluation_truncations": {
                name: int(values.sum()) for name, values in eval_truncated.items()
            },
            "bootstrap_mask": "Zero at true termination. At a cutoff, bootstrap from the observed successor before resetting.",
        },
    )
    print(output)
    print({name: stats["mean"] for name, stats in report["series"].items()})
    return output


if __name__ == "__main__":
    main()
