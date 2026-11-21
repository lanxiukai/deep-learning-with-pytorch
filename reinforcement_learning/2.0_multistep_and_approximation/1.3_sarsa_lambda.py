"""Action eligibility traces: Sarsa(0)/Sarsa(lambda), Q-learning/Watkins Q(lambda).

Current reading at a9023af: 7.2e-multistep.md section 4.3 covers mainline
Sarsa(lambda). Watkins Q(lambda) remains an existing extension; its historical
formula reference is 16ff2bc, 7.2e-multistep.md section 6.1. Retaining that
comparison does not add a curriculum task.
Input: one Cliff Walking task and explicit CPU budgets. Output:
raw trajectories, final tables, independent frozen-policy evaluation and plots.
No data dependency. Conventional online traces do not claim frozen-forward
step equivalence. Sample the next action before updating, and carry that action.
"""

from pathlib import Path

import numpy as np
from tqdm import tqdm

from dl_utils.classical_rl.eligibility_traces import run_sarsa_lambda
from dl_utils.classical_rl.tabular import cliff_walking
from dl_utils.filesystem.project_root import infer_project_root
from dl_utils.training.experiment_reporting import create_run, save_report, write_json

PROJECT_ROOT = infer_project_root()
OUTPUT_DIR = PROJECT_ROOT / "output/rl/classical_rl/sarsa_lambda"
NUM_RUNS = 20
NUM_EPISODES = 200
MAX_EPISODE_STEPS = 300
ROWS = 4
COLS = 6
GAMMA = 0.99
ALPHA = 0.05
EPSILON = 0.1
TRACE_DECAY = 0.7
EVALUATION_EPISODES = 20
EVALUATION_MAX_STEPS = 100
SEED = 42
METHODS = {
    "sarsa_0": ("sampled", 0.0, 5300),
    "sarsa_lambda": ("sampled", TRACE_DECAY, 5301),
    "q_learning": ("maximum", 0.0, 5302),
    "watkins_q_lambda": ("maximum", TRACE_DECAY, 5303),
}
THEORY_COMMIT = "a9023afa71ebca097dffabf786d770534a16848c"
HISTORICAL_THEORY_COMMIT = "16ff2bc193f898af62d9cc438a9a2a17cc1bb4bc"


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
            "gamma": GAMMA,
            "alpha": ALPHA,
            "epsilon": EPSILON,
            "methods": METHODS,
            "evaluation_episodes": EVALUATION_EPISODES,
            "evaluation_max_steps": EVALUATION_MAX_STEPS,
            "seed": SEED,
            "theory_commit": THEORY_COMMIT,
            "theory_reference_role": "Current Sarsa(lambda) curriculum; retained extensions use separate historical references",
            "theory_sections": "7.2e-multistep.md section 4.3: Sarsa(lambda)",
            "historical_theory_commit": HISTORICAL_THEORY_COMMIT,
            "historical_theory_sections": "7.2e-multistep.md section 6.1: Watkins Q(lambda)",
            "historical_theory_reference_role": "Historical formula reference for the retained Watkins comparison; not a curriculum task",
            "trace_convention": "Decay then accumulate current pair; Watkins cuts only AFTER current error update when its sampled successor is not an exact old-Q maximizer; reset clears traces",
            "seed_recipe": "make_rngs(seed,run,method_id); independent evaluation method_id+10000",
        },
        sources=[
            Path(__file__).resolve().relative_to(PROJECT_ROOT),
            Path("dl_utils/classical_rl/eligibility_traces.py"),
            Path("dl_utils/classical_rl/__init__.py"),
            Path("dl_utils/classical_rl/tabular.py"),
            Path("dl_utils/classical_rl/dynamic_programming.py"),
            Path("dl_utils/classical_rl/tabular_updates.py"),
            Path("dl_utils/classical_rl/experiment_support.py"),
            Path("dl_utils/training/experiment_reporting.py"),
            Path("dl_utils/filesystem/directories.py"),
        ],
        project_root=PROJECT_ROOT,
    )
    training, evaluation, exact_scores, tables, episode_logs, seeds, counters = (
        {},
        {},
        {},
        {},
        {},
        [],
        [],
    )
    for method, (bootstrap_kind, decay, method_id) in METHODS.items():
        with tqdm(total=NUM_RUNS, desc="Sarsa(lambda)", unit="run") as progress:
            (
                scores,
                eval_scores,
                exact,
                method_tables,
                episodes,
                trajectories,
                method_seeds,
                method_counters,
            ) = run_sarsa_lambda(
                mdp,
                method,
                bootstrap_kind,
                decay,
                method_id,
                base_seed=SEED,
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
        np.savez_compressed(
            output / f"{method}_trajectories.npz", allow_pickle=False, **trajectories
        )
        training[method], evaluation[method], exact_scores[method] = (
            scores,
            eval_scores,
            exact,
        )
        tables.update(
            {f"{method}_{name}": value for name, value in method_tables.items()}
        )
        episode_logs.update(
            {f"{method}_{name}": value for name, value in episodes.items()}
        )
        seeds.extend(method_seeds)
        counters.extend(method_counters)
    np.savez_compressed(output / "final_tables.npz", allow_pickle=False, **tables)
    np.savez_compressed(output / "episodes.npz", allow_pickle=False, **episode_logs)
    save_report(
        output,
        training,
        steps=np.arange(1, NUM_EPISODES + 1),
        xlabel="Learning episodes or capped fragments",
        ylabel="Observed undiscounted reward",
        title="Sarsa and Watkins action eligibility traces",
        name="training",
    )
    report = save_report(
        output,
        evaluation,
        steps=np.array([NUM_EPISODES]),
        xlabel="Fixed training episode budget",
        ylabel="Fresh frozen-policy observed reward prefix",
        title="Action traces: independent full learning runs",
        name="evaluation",
    )
    save_report(
        output,
        exact_scores,
        steps=np.array([NUM_EPISODES]),
        xlabel="Fixed training episode budget",
        ylabel="Exact discounted frozen-policy start value",
        title="Separate model-based evaluation reference",
        name="exact_evaluation",
    )
    write_json(output / "seeds.json", seeds)
    write_json(
        output / "protocol.json",
        {
            "status": "complete",
            "theory_commit": THEORY_COMMIT,
            "theory_reference_role": "Current Sarsa(lambda) curriculum; retained extensions use separate historical references",
            "theory_sections": "7.2e-multistep.md section 4.3: Sarsa(lambda)",
            "historical_theory_commit": HISTORICAL_THEORY_COMMIT,
            "historical_theory_sections": "7.2e-multistep.md section 6.1: Watkins Q(lambda)",
            "historical_theory_reference_role": "Historical formula reference for the retained Watkins comparison; not a curriculum task",
            "counters": counters,
            "all_runs_retained": True,
            "training_caps": {
                method: int(episode_logs[f"{method}_truncated"].sum())
                for method in METHODS
            },
            "evaluation_caps": {
                method: int(episode_logs[f"{method}_evaluation_truncated"].sum())
                for method in METHODS
            },
            "updates_equal_transitions": all(
                row["environment_steps"] == row["table_updates"] for row in counters
            ),
            "interpretation": "Learning return, finite evaluation prefix and exact discounted policy value are separate metrics; no general ranking.",
        },
    )
    print(output)
    print({method: row["mean"] for method, row in report["series"].items()})
    return output


if __name__ == "__main__":
    main()
