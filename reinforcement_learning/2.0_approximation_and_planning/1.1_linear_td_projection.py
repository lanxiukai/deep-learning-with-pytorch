"""Compare on-policy linear TD with Bellman and least-squares projections.

Reading: 7.2f-value-function-approximation.md sections 1–3 connect MC
regression and semi-gradient TD; section 5 points to the full linear theory.
The exact least-squares projection below is an oracle, not sampled MC training.
Use an ergodic three-state chain and its actual stationary distribution.
Save sampled transitions, weight histories, exact projection references and
across-run learning curves. CPU NumPy; no dataset or pretrained parameters.
"""

from pathlib import Path

import numpy as np
from tqdm import tqdm

from dl_utils.classical_rl.tabular import TabularMDP
from dl_utils.classical_rl.value_approximation import (
    linear_td_references,
    run_linear_td_projection,
)
from dl_utils.filesystem.project_root import infer_project_root
from dl_utils.training.experiment_reporting import create_run, save_report, write_json

PROJECT_ROOT = infer_project_root()
OUTPUT_DIR = PROJECT_ROOT / "output/rl/classical_rl/linear_td_projection"
TRANSITIONS = ((0.8, 0.2, 0.0), (0.0, 0.6, 0.4), (0.3, 0.0, 0.7))
REWARDS = (1.0, -1.0, 0.5)
FEATURES = ((1.0, -1.0), (1.0, 0.0), (1.0, 1.0))
GAMMA = 0.9
NUM_RUNS = 20
NUM_STEPS = 30000
RECORD_EVERY = 100
STEP_SIZE = 0.1
DECAY_SCALE = 1000.0
DECAY_POWER = 0.7
SEED = 42
THEORY_COMMIT = "197aa92a3a6387b0545ca938142d81e8105c3255"


def main():
    transition = np.asarray(TRANSITIONS, dtype=float)
    features = np.asarray(FEATURES, dtype=float)
    reward = np.asarray(REWARDS, dtype=float)
    mdp = TabularMDP(
        transition[:, None, :],
        np.broadcast_to(reward[:, None, None], (3, 1, 3)),
        np.zeros(3, dtype=bool),
    )
    (
        true_value,
        distribution,
        gram,
        A,
        b,
        td_weights,
        ls_weights,
        td_value,
        ls_value,
    ) = linear_td_references(mdp, transition, features, reward, GAMMA)
    output = create_run(
        OUTPUT_DIR,
        {
            "transitions": transition,
            "rewards": reward,
            "features": features,
            "gamma": GAMMA,
            "num_runs": NUM_RUNS,
            "num_steps": NUM_STEPS,
            "record_every": RECORD_EVERY,
            "step_size": STEP_SIZE,
            "decay_scale": DECAY_SCALE,
            "decay_power": DECAY_POWER,
            "seed": SEED,
            "theory_commit": THEORY_COMMIT,
            "theory_sections": "7.2f-value-function-approximation.md sections 1–3; section 5 linear-theory references",
            "theory_reference_role": "Current value-learning foundation; exact projection systems illustrate the referenced linear theory",
            "seed_recipe": "make_rngs(seed,run,80): actions stream draws stationary initial state; rewards stream samples transitions",
            "weighting": "The actual stationary distribution of the on-policy ergodic chain",
        },
        sources=[
            Path(__file__).resolve().relative_to(PROJECT_ROOT),
            Path("dl_utils/classical_rl/value_approximation.py"),
            Path("dl_utils/classical_rl/__init__.py"),
            Path("dl_utils/classical_rl/tabular.py"),
            Path("dl_utils/classical_rl/dynamic_programming.py"),
            Path("dl_utils/classical_rl/experiment_support.py"),
            Path("dl_utils/training/experiment_reporting.py"),
            Path("dl_utils/filesystem/directories.py"),
        ],
        project_root=PROJECT_ROOT,
    )
    with tqdm(total=NUM_RUNS, desc="Linear TD projection", unit="run") as progress:
        (
            steps,
            weight_history,
            states,
            rewards,
            seeds,
            predictions,
            weighted_rmse,
            distance_td,
            reference_td_error,
            reference_ls_error,
        ) = run_linear_td_projection(
            mdp,
            features,
            distribution,
            true_value,
            td_value,
            ls_value,
            base_seed=SEED,
            gamma=GAMMA,
            step_size=STEP_SIZE,
            decay_power=DECAY_POWER,
            decay_scale=DECAY_SCALE,
            num_runs=NUM_RUNS,
            num_steps=NUM_STEPS,
            record_every=RECORD_EVERY,
            on_run_complete=progress.update,
        )
    save_report(
        output,
        {
            "Sampled on-policy TD": weighted_rmse,
            "Projected Bellman fixed point": np.full(
                (1, len(steps)), reference_td_error
            ),
            "Least-squares value projection": np.full(
                (1, len(steps)), reference_ls_error
            ),
        },
        steps=steps,
        xlabel="Real on-policy transitions",
        ylabel="Stationary-distribution value RMSE",
        title="Linear TD and two different projection equations",
        metadata={
            "uncertainty": "20 independent sampled learning runs by default; one deterministic trajectory per reference",
            "reference": "Least-squares projection minimizes value error; TD solves A w=b, not that regression",
        },
    )
    save_report(
        output,
        {"Sampled on-policy TD": distance_td},
        steps=steps,
        xlabel="Real on-policy transitions",
        ylabel="Stationary RMSE to the TD fixed point",
        title="Finite-budget convergence toward the TD equation",
        name="fixed_point_distance",
    )
    np.savez_compressed(
        output / "trajectories.npz",
        states=states,
        rewards=rewards,
        weight_history=weight_history,
        recorded_steps=steps,
    )
    write_json(
        output / "references.json",
        {
            "stationary_distribution": distribution,
            "true_value": true_value,
            "A": A,
            "b": b,
            "td_weights": td_weights,
            "ls_weights": ls_weights,
            "td_value": td_value,
            "ls_value": ls_value,
            "td_equation_residual": float(np.linalg.norm(A @ td_weights - b)),
            "ls_projection_residual": float(
                np.linalg.norm(
                    gram @ ls_weights - features.T @ (distribution * true_value)
                )
            ),
        },
    )
    write_json(
        output / "final_states.json",
        {"weights": weight_history[:, -1], "predicted_values": predictions[:, -1]},
    )
    write_json(output / "seeds.json", seeds)
    print(output)
    return output


if __name__ == "__main__":
    main()
