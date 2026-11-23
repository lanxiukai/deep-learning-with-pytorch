"""Compare truncated policy iteration (Math-RL Algorithm 4.3) on a slippery grid.

Evaluate the initial policy for j sweeps to obtain v_0, then alternate greedy
improvement and truncated evaluation. Record one optimality residual per policy index.
"""

import numpy as np

from dl_utils.classical_rl.dynamic_programming import compare_truncations
from dl_utils.classical_rl.tabular import gridworld
from dl_utils.filesystem.directories import reset_dir
from dl_utils.filesystem.project_root import infer_project_root
from dl_utils.training.experiment_reporting import write_json

OUTPUT_DIR = infer_project_root() / "output/rl/classical_rl/dynamic_programming"
ROWS = 4
COLS = 4
SLIP_PROBABILITY = 0.2
INITIAL_POLICY = (0.25, 0.25, 0.25, 0.25)  # Up, down, left, right.
GAMMA_VALUES = (0.1, 0.3, 0.5, 0.9, 0.99)
DELTA = 1e-10  # Set to None for a fixed outer budget.
MAX_OUTER_ITERATIONS = 35
J_TRUNCATE_VALUES = (1, 3, 10)


def _save_residual_plot(
    case: str, label: str, curves: dict[str, tuple[np.ndarray, np.ndarray]]
) -> None:
    from dl_utils.plot.curves import save_convergence_comparison

    grid = f"{ROWS}x{COLS} grid with {100 * SLIP_PROBABILITY:g}% side slip"
    save_convergence_comparison(
        curves,
        OUTPUT_DIR / f"convergence_{case}.png",
        xlabel="Policy index (0 = evaluated initial policy)",
        ylabel="Maximum Bellman optimality residual",
        title=f"{grid} ({label})",
    )


def main():
    mdp = gridworld(ROWS, COLS, slip_probability=SLIP_PROBABILITY)
    solutions, summaries, curves_by_gamma = compare_truncations(
        mdp,
        GAMMA_VALUES,
        J_TRUNCATE_VALUES,
        initial_policy=INITIAL_POLICY,
        max_outer_iterations=MAX_OUTER_ITERATIONS,
        residual_tolerance=DELTA,
    )
    reset_dir(OUTPUT_DIR)
    for gamma, curves in curves_by_gamma.items():
        _save_residual_plot(
            f"gamma_{gamma}",
            rf"$\gamma={gamma}$",
            {f"j = {j}": curve for j, curve in curves.items()},
        )

    for j in J_TRUNCATE_VALUES:
        discount_curves = {
            rf"$\gamma={gamma}$": curves[j] for gamma, curves in curves_by_gamma.items()
        }
        _save_residual_plot(f"j_{j}", f"$j={j}$", discount_curves)

    np.savez_compressed(OUTPUT_DIR / "solutions.npz", allow_pickle=False, **solutions)
    write_json(OUTPUT_DIR / "summary.json", summaries)
    print(OUTPUT_DIR)
    return OUTPUT_DIR


if __name__ == "__main__":
    main()
