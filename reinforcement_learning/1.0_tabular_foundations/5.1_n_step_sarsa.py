"""Online n-step Sarsa with actual successor actions and complete tail flushing.

Input: the small cliff task, fixed epsilon-soft behavior and n values below.
Output: training rewards, full budgets/end flags, Q tables and independent
frozen evaluation. Cutoff boundary Q is frozen before the final full-window
update and pending-tail flush. Prerequisite: locked CPU environment.
"""

from pathlib import Path

import numpy as np
from tqdm import tqdm

from dl_utils.classical_rl.multistep import run_n_step_sarsa
from dl_utils.classical_rl.tabular import cliff_walking
from dl_utils.filesystem.project_root import infer_project_root
from dl_utils.training.experiment_reporting import create_run, save_report, write_json

PROJECT_ROOT = infer_project_root()
OUTPUT_DIR = PROJECT_ROOT / "output/rl/classical_rl/n_step_sarsa"
NUM_RUNS = 20
NUM_EPISODES = 300
MAX_EPISODE_STEPS = 500
ROWS, COLS = 4, 6
N_STEPS = (1, 4, 8)
ALPHA = 0.1
GAMMA = 1.0
EPSILON = 0.1
SEED = 42
ALGORITHM_ID_BASE = 5100
EVALUATION_EPISODES = 30
EVALUATION_MAX_STEPS = 200


def main():
    mdp = cliff_walking(ROWS, COLS)
    output = create_run(
        OUTPUT_DIR,
        {
            "task": "cliff_walking",
            "rows": ROWS,
            "cols": COLS,
            "num_runs": NUM_RUNS,
            "num_episodes": NUM_EPISODES,
            "max_episode_steps": MAX_EPISODE_STEPS,
            "n_steps": N_STEPS,
            "alpha": ALPHA,
            "gamma": GAMMA,
            "epsilon": EPSILON,
            "evaluation_episodes": EVALUATION_EPISODES,
            "evaluation_max_steps": EVALUATION_MAX_STEPS,
            "budget": "Equal episode caps; actual transition counts retained separately",
            "cutoff_boundary": "Q(S_L,A_L) sampled and frozen before final full-window update and tail flush",
            "seed_recipe": {
                "entropy": SEED,
                "training_algorithm_id": f"{ALGORITHM_ID_BASE} + n",
                "evaluation_id_offset": 10000,
                "spawn_key": ["run_index", "algorithm_id", "stream_id"],
                "stream_ids": {"actions": 0, "rewards": 1},
            },
        },
        sources=[
            Path(__file__).resolve().relative_to(PROJECT_ROOT),
            Path("dl_utils/classical_rl/multistep.py"),
            Path("dl_utils/classical_rl/prediction.py"),
            Path("dl_utils/classical_rl/eligibility_traces.py"),
            Path("dl_utils/classical_rl/tabular.py"),
            Path("dl_utils/classical_rl/tabular_updates.py"),
            Path("dl_utils/classical_rl/experiment_support.py"),
            Path("dl_utils/training/experiment_reporting.py"),
            Path("dl_utils/filesystem/directories.py"),
        ],
        project_root=PROJECT_ROOT,
    )
    with tqdm(
        total=NUM_RUNS * len(N_STEPS), desc="N-step Sarsa", unit="run"
    ) as progress:
        (returns, interactions, evaluation, logs, tables, seeds) = run_n_step_sarsa(
            mdp,
            base_seed=SEED,
            algorithm_id_base=ALGORITHM_ID_BASE,
            alpha=ALPHA,
            epsilon=EPSILON,
            gamma=GAMMA,
            num_runs=NUM_RUNS,
            num_episodes=NUM_EPISODES,
            max_episode_steps=MAX_EPISODE_STEPS,
            n_steps=N_STEPS,
            evaluation_episodes=EVALUATION_EPISODES,
            evaluation_max_steps=EVALUATION_MAX_STEPS,
            on_run_complete=progress.update,
        )
    np.savez_compressed(output / "final_tables.npz", allow_pickle=False, **tables)
    np.savez_compressed(output / "episodes.npz", allow_pickle=False, **logs)
    write_json(output / "seeds.json", seeds)
    steps = np.arange(1, NUM_EPISODES + 1)
    save_report(
        output,
        returns,
        steps=steps,
        xlabel="Training episodes or capped fragments",
        ylabel="Undiscounted observed reward (prefix at cutoff)",
        title="Online n-step Sarsa",
        name="training",
    )
    save_report(
        output,
        interactions,
        steps=steps,
        xlabel="Training episodes or capped fragments",
        ylabel="Actual environment transitions",
        title="n-step Sarsa interaction budgets",
        name="interactions",
    )
    report = save_report(
        output,
        evaluation,
        steps=np.array([NUM_EPISODES]),
        xlabel="Fixed training budget (episodes)",
        ylabel="Mean frozen greedy reward (prefix at cutoff)",
        title="Fresh-RNG n-step Sarsa evaluation",
        name="evaluation",
    )
    write_json(
        output / "protocol.json",
        {
            "status": "complete",
            "all_runs_retained": True,
            "training_truncations": {
                name: int(logs[f"{name}_truncated"].sum()) for name in returns
            },
            "evaluation_truncations": {
                name: int(logs[f"{name}_evaluation_truncated"].sum())
                for name in returns
            },
            "updates_equal_transitions": all(
                np.array_equal(logs[f"{name}_lengths"], logs[f"{name}_updates"])
                for name in returns
            ),
        },
    )
    print(output)
    print({name: stats["mean"] for name, stats in report["series"].items()})
    return output


if __name__ == "__main__":
    main()
