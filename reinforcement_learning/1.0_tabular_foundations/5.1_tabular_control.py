"""Sarsa, Expected Sarsa and Q-learning on the same cliff MDP.

Input: cliff contact resets without terminating; fixed episode and step caps.
Output: per-run exploratory returns, budgets, final tables and fresh frozen
greedy evaluation. Prerequisites: locked CPU NumPy/Matplotlib environment.
"""

import numpy as np
from tqdm import tqdm

from dl_utils.classical_rl.tabular import cliff_walking
from dl_utils.classical_rl.temporal_difference import run_tabular_control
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
METHOD_IDS = {
    "sarsa": 4100,
    "expected_sarsa": 4101,
    "q_learning": 4102,
}


def main():
    mdp = cliff_walking(ROWS, COLS)
    output = create_run(
        OUTPUT_DIR,
        {
            "task": "cliff_walking",
            "rows": ROWS,
            "cols": COLS,
            "cliff_semantics": "Reward -100 and reset to start, not terminal; other steps -1",
            "num_runs": NUM_RUNS,
            "num_episodes": NUM_EPISODES,
            "max_episode_steps": MAX_EPISODE_STEPS,
            "alpha": ALPHA,
            "gamma": GAMMA,
            "epsilon": EPSILON,
            "budget_comparison": "Same episode caps; actual environment-step counts are recorded, not assumed equal",
            "evaluation_episodes": EVALUATION_EPISODES,
            "evaluation_max_steps": EVALUATION_MAX_STEPS,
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
    # Fixed nonterminal transition with disagreeing action rankings.
    selector = np.array([1.0, 3.0])
    evaluator = np.array([4.0, 2.0])
    action = selector.argmax()
    policy = np.full(2, EPSILON / 2)
    policy[action] += 1 - EPSILON
    reward = -1.0
    write_json(
        output / "fixed_targets.json",
        {
            "reward": reward,
            "selector": selector,
            "evaluator": evaluator,
            "sampled_next_action": 0,
            "sarsa": reward + GAMMA * selector[0],
            "expected_sarsa": reward + GAMMA * (policy @ selector),
            "q_learning": reward + GAMMA * selector.max(),
            "double_q": reward + GAMMA * evaluator[action],
        },
    )
    with tqdm(
        total=NUM_RUNS * len(METHOD_IDS), desc="Tabular control", unit="run"
    ) as progress:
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
            alpha=ALPHA,
            epsilon=EPSILON,
            gamma=GAMMA,
            num_runs=NUM_RUNS,
            num_episodes=NUM_EPISODES,
            max_episode_steps=MAX_EPISODE_STEPS,
            evaluation_episodes=EVALUATION_EPISODES,
            evaluation_max_steps=EVALUATION_MAX_STEPS,
            on_run_complete=progress.update,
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
        title="Exploratory cliff learning",
        name="training",
    )
    save_report(
        output,
        {name: values.cumsum(axis=1) for name, values in lengths.items()},
        steps=np.arange(1, NUM_EPISODES + 1),
        xlabel="Training episodes or capped fragments",
        ylabel="Actual environment transitions",
        title="Recorded interaction budgets",
        name="interactions",
    )
    report = save_report(
        output,
        {name: values.mean(axis=1)[:, None] for name, values in evaluation.items()},
        steps=np.array([NUM_EPISODES]),
        xlabel="Fixed training budget (episodes)",
        ylabel="Mean frozen greedy reward (prefix at cutoff)",
        title="Fresh-RNG frozen cliff evaluation",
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
            "bootstrap_mask": "Only true termination; all cutoff successors bootstrap before resetting",
        },
    )
    print(output)
    print({name: stats["mean"] for name, stats in report["series"].items()})
    return output


if __name__ == "__main__":
    main()
