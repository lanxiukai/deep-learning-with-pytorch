"""Dyna-Q: real Q-learning followed by 0, 5, or 20 learned-model backups.

Current reading at a9023af: 7.2d-mc-td.md section 6. This shared classical
experiment follows one-step tabular control; its directory is a topic grouping.
All methods share the same deterministic 6x9 maze and real interaction budget.
The model stores genuine termination; a goal transition never bootstraps. Saved
Q/model tables and raw interaction records belong to independent full runs.
"""

from pathlib import Path

import numpy as np
from tqdm import tqdm

from dl_utils.classical_rl.dyna import run_dyna_q
from dl_utils.classical_rl.experiment_support import save_dyna_run
from dl_utils.classical_rl.tabular import maze
from dl_utils.training.experiment_reporting import create_run, save_report, write_json

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "output/rl/model_based/dyna_q"
NUM_RUNS = 20
REAL_STEPS = 3000
PLANNING_STEPS = (0, 5, 20)
ALPHA = 0.5
GAMMA = 0.95
EPSILON = 0.1
SEED = 42
RECORD_EVERY = 50
THEORY_COMMIT = "a9023afa71ebca097dffabf786d770534a16848c"


def main():
    config = {
        "task": "stationary deterministic 6x9 maze",
        "num_runs": NUM_RUNS,
        "real_steps": REAL_STEPS,
        "planning_steps": PLANNING_STEPS,
        "alpha": ALPHA,
        "gamma": GAMMA,
        "epsilon": EPSILON,
        "seed": SEED,
        "record_every": RECORD_EVERY,
        "theory_commit": THEORY_COMMIT,
        "theory_sections": "7.2d-mc-td.md section 6: Dyna-Q",
        "theory_reference_role": "Current shared classical experiment after one-step tabular control",
        "seed_recipe": "PCG64 SeedSequence(seed, spawn_key=(run,600+n,stream)); action=0,environment=1,planning=2",
    }
    sources = [
        Path(__file__).resolve().relative_to(PROJECT_ROOT),
        Path("dl_utils/classical_rl/dyna.py"),
        Path("dl_utils/classical_rl/experiment_support.py"),
        Path("dl_utils/classical_rl/planning.py"),
        Path("dl_utils/classical_rl/tabular_updates.py"),
        Path("dl_utils/training/experiment_reporting.py"),
        Path("dl_utils/filesystem/directories.py"),
        Path("dl_utils/classical_rl/tabular.py"),
        Path("dl_utils/classical_rl/dynamic_programming.py"),
    ]
    output = create_run(OUTPUT_DIR, config, sources=sources, project_root=PROJECT_ROOT)
    mdp = maze()
    checkpoints = np.arange(RECORD_EVERY, REAL_STEPS + 1, RECORD_EVERY)
    curves, streams, totals = {}, [], []
    for planning_steps in PLANNING_STEPS:
        label = f"Dyna-Q: {planning_steps} planning backups"
        scores = np.zeros((NUM_RUNS, len(checkpoints)))
        for run_index in tqdm(range(NUM_RUNS), desc=label, unit="run"):
            scores[run_index], seed_record, metric, arrays, model = run_dyna_q(
                mdp,
                planning_steps,
                run_index,
                base_seed=SEED,
                real_steps=REAL_STEPS,
                record_every=RECORD_EVERY,
                alpha=ALPHA,
                epsilon=EPSILON,
                gamma=GAMMA,
            )
            streams.append(seed_record)
            totals.append(metric)
            save_dyna_run(
                output / f"n{planning_steps}_run{run_index:02d}.npz", arrays, model
            )
        curves[label] = scores
    write_json(output / "seeds.json", streams)
    write_json(output / "run_metrics.json", totals)
    save_report(
        output,
        curves,
        steps=checkpoints,
        xlabel="Real environment interactions per run",
        ylabel="Cumulative goal arrivals",
        title="Dyna-Q: planning budget at a fixed real interaction budget",
        metadata={
            "model": "learned deterministic last-transition table",
            "updates": "one real update then n model updates",
            "terminal_mask": "zero continuation only at genuine goal",
            "metrics": "unsmoothed checkpoint totals",
        },
        name="goals",
    )
    print(f"Saved Dyna-Q records to {output.relative_to(PROJECT_ROOT, walk_up=True)}")


if __name__ == "__main__":
    main()
