"""Changing mazes: Dyna-Q versus Dyna-Q+ with a real-time exploration bonus.

Retained extension, without a separate a9023af curriculum task. Historical
formula reference: 16ff2bc, 7.2f-planning.md section 2.4. Ordinary Dyna-Q is
the current shared classical baseline in 7.2d-mc-td.md section 6.

Each maze changes after CHANGE_STEP real actions. Dyna-Q+ initializes untried
actions at observed states as zero-reward self loops, and adds kappa*sqrt(tau)
only during model planning. Model queries never reset the real-action clock.
"""

from pathlib import Path

import numpy as np
from tqdm import tqdm

from dl_utils.classical_rl.dyna import run_dyna_q_plus
from dl_utils.classical_rl.experiment_support import save_dyna_run
from dl_utils.classical_rl.tabular import maze
from dl_utils.training.experiment_reporting import create_run, save_report, write_json

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "output/rl/model_based/dyna_q_plus"
NUM_RUNS = 20
REAL_STEPS = 5000
CHANGE_STEP = 2000
PLANNING_STEPS = 20
ALPHA = 0.5
GAMMA = 0.95
EPSILON = 0.1
KAPPA = 0.001
SEED = 42
RECORD_EVERY = 100
CURRICULUM_COMMIT = "a9023afa71ebca097dffabf786d770534a16848c"
HISTORICAL_THEORY_COMMIT = "16ff2bc193f898af62d9cc438a9a2a17cc1bb4bc"


def main():
    config = {
        "num_runs": NUM_RUNS,
        "real_steps": REAL_STEPS,
        "change_after_real_step": CHANGE_STEP,
        "planning_steps": PLANNING_STEPS,
        "alpha": ALPHA,
        "gamma": GAMMA,
        "epsilon": EPSILON,
        "kappa": KAPPA,
        "seed": SEED,
        "record_every": RECORD_EVERY,
        "layouts": ["blocking", "shortcut"],
        "curriculum_commit": CURRICULUM_COMMIT,
        "curriculum_scope": "Retained Dyna-Q+ extension; ordinary Dyna-Q is the 7.2d section 6 foundation",
        "historical_theory_commit": HISTORICAL_THEORY_COMMIT,
        "historical_theory_sections": "7.2f-planning.md section 2.4: Dyna-Q+",
        "historical_theory_reference_role": "Historical formula reference; not a curriculum task",
        "seed_recipe": "PCG64 SeedSequence(seed,spawn_key=(run,610+2*layout+method,stream)); action=0,environment=1,planning=2",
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
    checkpoints = np.arange(RECORD_EVERY, REAL_STEPS + 1, RECORD_EVERY)
    streams, metrics = [], []
    for layout_index, layout in enumerate(("blocking", "shortcut")):
        original, changed = maze(layout=layout), maze(layout=layout, changed=True)
        curves, rates = {}, {}
        for plus in (False, True):
            label = "Dyna-Q+" if plus else "Dyna-Q"
            scores = np.zeros((NUM_RUNS, len(checkpoints)))
            windows = np.zeros_like(scores)
            for run_index in tqdm(
                range(NUM_RUNS), desc=f"{layout}: {label}", unit="run"
            ):
                (
                    scores[run_index],
                    windows[run_index],
                    seed_record,
                    metric,
                    arrays,
                    model,
                ) = run_dyna_q_plus(
                    original,
                    changed,
                    layout,
                    layout_index,
                    plus,
                    label,
                    run_index,
                    base_seed=SEED,
                    real_steps=REAL_STEPS,
                    record_every=RECORD_EVERY,
                    change_step=CHANGE_STEP,
                    planning_steps=PLANNING_STEPS,
                    alpha=ALPHA,
                    epsilon=EPSILON,
                    gamma=GAMMA,
                    kappa=KAPPA,
                )
                streams.append(seed_record)
                metrics.append(metric)
                save_dyna_run(
                    output / f"{layout}_{int(plus)}_run{run_index:02d}.npz",
                    arrays,
                    model,
                )
            curves[label], rates[label] = scores, windows
        protocol = {
            "change_after_real_step": CHANGE_STEP,
            "planning_bonus_only": True,
            "bonus_clock": "elapsed real interactions; planning never refreshes timestamps",
            "untried_model": "Dyna-Q+ only: zero reward nonterminal self loop at observed states",
            "change_semantics": "next real action uses changed maze; learned model is not reset",
        }
        save_report(
            output,
            curves,
            steps=checkpoints,
            xlabel="Real environment interactions per run",
            ylabel="Cumulative goal arrivals",
            title=f"{layout.capitalize()} maze: change after step {CHANGE_STEP}",
            metadata=protocol,
            name=f"{layout}_goals",
        )
        save_report(
            output,
            rates,
            steps=checkpoints,
            xlabel="Real environment interactions per run",
            ylabel=f"Goals in the previous {RECORD_EVERY} real steps",
            title=f"{layout.capitalize()} maze: disjoint-window adaptation",
            metadata=protocol,
            name=f"{layout}_windows",
        )
    write_json(output / "seeds.json", streams)
    write_json(output / "run_metrics.json", metrics)
    print(f"Saved Dyna-Q+ records to {output.relative_to(PROJECT_ROOT, walk_up=True)}")


if __name__ == "__main__":
    main()
