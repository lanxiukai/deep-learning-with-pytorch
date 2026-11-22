"""TD(lambda) with accumulating/replacing traces and a frozen-value identity.

Input: fixed-policy random-walk samples, explicit gamma/lambda and budgets.
Output: prediction curves, final values/counts, episode end flags, seeds and
an offline accumulating forward/backward check on a repeated-state trajectory.
Prerequisites: locked CPU environment. No claim of general online equivalence.
"""

from pathlib import Path

import numpy as np
from tqdm import tqdm

from dl_utils.classical_rl.dynamic_programming import exact_policy_value
from dl_utils.classical_rl.eligibility_traces import frozen_consistency
from dl_utils.classical_rl.multistep import run_multistep_prediction
from dl_utils.classical_rl.tabular import random_walk
from dl_utils.filesystem.project_root import infer_project_root
from dl_utils.training.experiment_reporting import create_run, save_report, write_json

PROJECT_ROOT = infer_project_root()
OUTPUT_DIR = PROJECT_ROOT / "output/rl/classical_rl/paired_td_lambda"
NUM_RUNS = 20
NUM_EPISODES = 300
MAX_EPISODE_STEPS = 120
NUM_NONTERMINAL = 9
ALPHA = 0.1
GAMMA = 1.0
TRACE_DECAY = 0.8
SEED = 42
STREAM_ID = 5000  # Same walk and fragment budget as 1.0_multistep_prediction.py.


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
            "lambda": TRACE_DECAY,
            "td_0_lambda": 0.0,
            "policy": policy,
            "trace_reset": "Every new episode or restarted capped fragment",
            "seed_recipe": {
                "entropy": SEED,
                "algorithm_id": STREAM_ID,
                "spawn_key": ["run_index", "algorithm_id", "stream_id"],
                "stream_ids": {"actions": 0, "rewards": 1},
            },
        },
        sources=[
            Path(__file__).resolve().relative_to(PROJECT_ROOT),
            Path("dl_utils/classical_rl/eligibility_traces.py"),
            Path("dl_utils/classical_rl/multistep.py"),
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
    # Same frozen table and complete trajectory for both algebraic views;
    # repeated state 1 tests accumulation rather than a one-visit special case.
    check = frozen_consistency(
        [1, 2, 1, 3], [0.2, -0.1, 1.0], [0.0, 0.3, -0.2, 0.0], 0.9, 0.7, terminated=True
    )
    write_json(output / "frozen_forward_backward.json", check)
    with tqdm(total=NUM_RUNS, desc="TD(lambda)", unit="run") as progress:
        (errors, tables, logs, seeds) = run_multistep_prediction(
            mdp,
            policy,
            truth,
            base_seed=SEED,
            stream_id=STREAM_ID,
            n_steps=(),
            trace_methods={
                "td_0": ("accumulating", 0.0),
                "accumulating": ("accumulating", TRACE_DECAY),
                "replacing": ("replacing", TRACE_DECAY),
            },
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
        title="TD(lambda): accumulating and replacing state traces",
        metadata={
            "online_algorithm": "Conventional TD(lambda); no true-online equivalence claim",
            "offline_identity": "Frozen values with accumulating traces only",
        },
    )
    write_json(
        output / "protocol.json",
        {
            "status": "complete",
            "all_runs_retained": True,
            "truncations": int(logs["truncated"].sum()),
            "frozen_per_visit_maximum_error": check["maximum_per_visit_error"],
            "frozen_identity_maximum_error": check["maximum_absolute_difference"],
        },
    )
    print(output)
    print({name: stats["mean"] for name, stats in report["series"].items()})
    return output


if __name__ == "__main__":
    main()
