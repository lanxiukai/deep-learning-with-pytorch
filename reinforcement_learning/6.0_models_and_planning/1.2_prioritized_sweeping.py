"""Uniform Dyna-Q and prioritized sweeping on one deterministic maze.

Retained search-control extension, without a separate a9023af curriculum task.
Historical formula reference: 16ff2bc, 7.2f-planning.md section 2.4. Ordinary
Dyna-Q remains the shared classical baseline in 7.2d-mc-td.md section 6.

Uniform Dyna-Q makes a direct real update, then n model backups. Standard
prioritized sweeping queues the real transition residual and performs up to n
model backups, propagating changes through predecessors. Both keep the same
real budget; their actual value updates and model queries are reported separately.
"""

from pathlib import Path

import numpy as np
from tqdm import tqdm

from dl_utils.classical_rl.dyna import run_prioritized_sweeping
from dl_utils.classical_rl.experiment_support import save_dyna_run
from dl_utils.classical_rl.tabular import maze
from dl_utils.training.experiment_reporting import create_run, save_report, write_json

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "output/rl/model_based/prioritized_sweeping"
NUM_RUNS = 20
REAL_STEPS = 3000
PLANNING_STEPS = 10
ALPHA = 1.0
GAMMA = 0.95
EPSILON = 0.1
PRIORITY_THRESHOLD = 1e-8
SEED = 42
RECORD_EVERY = 50
CURRICULUM_COMMIT = "a9023afa71ebca097dffabf786d770534a16848c"
HISTORICAL_THEORY_COMMIT = "16ff2bc193f898af62d9cc438a9a2a17cc1bb4bc"


def main():
    config = {
        "num_runs": NUM_RUNS,
        "real_steps": REAL_STEPS,
        "planning_steps": PLANNING_STEPS,
        "alpha": ALPHA,
        "gamma": GAMMA,
        "epsilon": EPSILON,
        "priority_threshold": PRIORITY_THRESHOLD,
        "seed": SEED,
        "record_every": RECORD_EVERY,
        "curriculum_commit": CURRICULUM_COMMIT,
        "curriculum_scope": "Retained prioritized-sweeping extension; ordinary Dyna-Q is the 7.2d section 6 foundation",
        "historical_theory_commit": HISTORICAL_THEORY_COMMIT,
        "historical_theory_sections": "7.2f-planning.md section 2.4: prioritized sweeping",
        "historical_theory_reference_role": "Historical formula reference; not a curriculum task",
        "seed_recipe": "PCG64 SeedSequence(seed,spawn_key=(run,620+method,stream)); action=0,environment=1,planning=2",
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
    curves, costs, streams, metrics = {}, {}, [], []
    for prioritized in (False, True):
        label = "Prioritized sweeping" if prioritized else "Uniform Dyna-Q"
        scores = np.zeros((NUM_RUNS, len(checkpoints)))
        backups = np.zeros_like(scores)
        for run_index in tqdm(range(NUM_RUNS), desc=label, unit="run"):
            (
                scores[run_index],
                backups[run_index],
                seed_record,
                metric,
                arrays,
                model,
            ) = run_prioritized_sweeping(
                mdp,
                prioritized,
                label,
                run_index,
                base_seed=SEED,
                real_steps=REAL_STEPS,
                record_every=RECORD_EVERY,
                planning_steps=PLANNING_STEPS,
                priority_threshold=PRIORITY_THRESHOLD,
                alpha=ALPHA,
                epsilon=EPSILON,
                gamma=GAMMA,
            )
            streams.append(seed_record)
            metrics.append(metric)
            save_dyna_run(
                output / f"method{int(prioritized)}_run{run_index:02d}.npz",
                arrays,
                model,
            )
        curves[label], costs[label] = scores, backups
    write_json(output / "seeds.json", streams)
    write_json(output / "run_metrics.json", metrics)
    protocol = {
        "real_interactions_equal": True,
        "model_backups": "at most planning_steps per real action; queue can empty",
        "priority_cost": "all predecessor-model queries reported separately",
        "terminal_mask": "retained in model and every priority/backup",
        "predecessors": "remove obsolete link when a modeled successor changes",
        "queue": "versioned lazy deletion plus residual check at pop",
    }
    save_report(
        output,
        curves,
        steps=checkpoints,
        xlabel="Real environment interactions per run",
        ylabel="Cumulative goal arrivals",
        title="Prioritized sweeping versus uniform model backups",
        metadata=protocol,
        name="goals",
    )
    save_report(
        output,
        costs,
        steps=checkpoints,
        xlabel="Real environment interactions per run",
        ylabel="Cumulative model value backups",
        title="Actual planning work at equal real interaction budgets",
        metadata=protocol,
        name="backups",
    )
    print(
        f"Saved prioritized-sweeping records to {output.relative_to(PROJECT_ROOT, walk_up=True)}"
    )


if __name__ == "__main__":
    main()
