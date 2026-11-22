"""Compare n-step TD and accumulating TD(lambda) on the same random walks.

Each fixed-policy fragment is sampled once for all methods. At a cutoff the
short final windows bootstrap from the pre-reset state.
"""

from pathlib import Path

import numpy as np
from tqdm import tqdm

from dl_utils.classical_rl.dynamic_programming import exact_policy_value
from dl_utils.classical_rl.multistep import run_multistep_prediction
from dl_utils.classical_rl.tabular import random_walk
from dl_utils.filesystem.project_root import infer_project_root
from dl_utils.training.experiment_reporting import create_run, save_report, write_json

PROJECT_ROOT = infer_project_root()
OUTPUT_DIR = PROJECT_ROOT / "output/rl/classical_rl/multistep_prediction"
NUM_RUNS = 20
NUM_EPISODES = 300
MAX_EPISODE_STEPS = 120
NUM_NONTERMINAL = 9
N_STEPS = (1, 4, 8)
ALPHA = 0.1
GAMMA = 1.0
SEED = 42
STREAM_ID = 5000
TRACE_DECAY = 0.8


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
            "n_steps": N_STEPS,
            "lambda": TRACE_DECAY,
            "shared_fragments": True,
            "alpha": ALPHA,
            "gamma": GAMMA,
            "policy": policy,
            "boundary": "Terminal zero; cutoff value frozen before final full-window update and tail flushing",
            "seed_recipe": {
                "entropy": SEED,
                "algorithm_id": STREAM_ID,
                "spawn_key": ["run_index", "algorithm_id", "stream_id"],
                "stream_ids": {"actions": 0, "rewards": 1},
            },
        },
        sources=[
            Path(__file__).resolve().relative_to(PROJECT_ROOT),
            Path("dl_utils/classical_rl/multistep.py"),
            Path("dl_utils/classical_rl/eligibility_traces.py"),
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
    with tqdm(
        total=NUM_RUNS, desc="Paired n-step TD and traces", unit="run"
    ) as progress:
        errors, tables, logs, seeds = run_multistep_prediction(
            mdp,
            policy,
            truth,
            base_seed=SEED,
            stream_id=STREAM_ID,
            trace_methods={"td_lambda": ("accumulating", TRACE_DECAY)},
            alpha=ALPHA,
            gamma=GAMMA,
            num_runs=NUM_RUNS,
            num_episodes=NUM_EPISODES,
            max_episode_steps=MAX_EPISODE_STEPS,
            n_steps=N_STEPS,
            on_run_complete=progress.update,
        )
    np.savez_compressed(
        output / "final_tables.npz",
        allow_pickle=False,
        truth=truth,
        policy=policy,
        **tables,
    )
    np.savez_compressed(output / "episodes.npz", allow_pickle=False, **logs)
    write_json(output / "seeds.json", seeds)
    report = save_report(
        output,
        errors,
        steps=np.arange(1, NUM_EPISODES + 1),
        xlabel="Training episodes or capped fragments",
        ylabel="Nonterminal value RMSE",
        title="N-step TD and TD(lambda) on shared fragments",
    )
    write_json(
        output / "protocol.json",
        {
            "status": "complete",
            "all_runs_retained": True,
            "truncations": int(logs["truncated"].sum()),
            "updates_equal_transitions": all(
                np.array_equal(
                    tables[f"{name}_counts"].sum(axis=1), logs["lengths"].sum(axis=1)
                )
                for name in errors
            ),
        },
    )
    print(output)
    print({name: stats["mean"] for name, stats in report["series"].items()})
    return output


if __name__ == "__main__":
    main()
