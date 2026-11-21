"""Plot convergence to the Bellman optimality equation on a slippery grid.

Set J_TRUNCATE_VALUES to the positive sweep counts to compare. One sweep gives
synchronous value iteration. Evaluating each greedy policy to its fixed point
would give exact policy iteration.
The plotted runs share the DELTA residual threshold and MAX_OUTER_ITERATIONS cap.
Fixed-policy evaluation and the reference VI run use a residual tolerance of 1e-12.
Write one convergence plot per discount and one per truncation length.
"""

import numpy as np
from tqdm import tqdm

from dl_utils.classical_rl.dynamic_programming import iter_dp_comparisons
from dl_utils.classical_rl.tabular import gridworld
from dl_utils.filesystem.directories import reset_dir
from dl_utils.filesystem.project_root import infer_project_root
from dl_utils.training.experiment_reporting import write_json

OUTPUT_DIR = infer_project_root() / "output/rl/classical_rl/dynamic_programming"
ROWS = 4
COLS = 4
SLIP_PROBABILITY = 0.2
GAMMA_VALUES = (0.1, 0.3, 0.5, 0.9, 0.99)
DELTA = 1e-10  # Set to None for a fixed outer budget.
MAX_OUTER_ITERATIONS = 35
J_TRUNCATE_VALUES = (1, 3, 10)


def main():
    from dl_utils.plot.curves import save_convergence_comparison

    mdp = gridworld(ROWS, COLS, slip_probability=SLIP_PROBABILITY)
    output = OUTPUT_DIR
    reset_dir(output)
    model = {"P": mdp.P, "rewards": mdp.rewards, "terminal": mdp.terminal}
    policy_data, control_data = dict(model), dict(model)
    policy_summary, control_summary = {}, {}
    curves_by_j = {j: {} for j in J_TRUNCATE_VALUES}
    grid_title = f"{ROWS}x{COLS} grid with {100 * SLIP_PROBABILITY:g}% side slip"
    total_stages = len(GAMMA_VALUES) * (len(J_TRUNCATE_VALUES) + 2)
    total_stages += len(curves_by_j)
    with tqdm(total=total_stages, desc="DP experiments", unit="stage") as progress:

        def show_stage(gamma: float, j_truncate: int | None) -> None:
            label = (
                "uniform policy evaluation"
                if j_truncate is None
                else f"j = {j_truncate}"
            )
            progress.set_postfix_str(f"gamma={gamma}, {label}")

        for comparison in iter_dp_comparisons(
            mdp,
            GAMMA_VALUES,
            J_TRUNCATE_VALUES,
            max_outer_iterations=MAX_OUTER_ITERATIONS,
            residual_tolerance=DELTA,
            on_stage_start=show_stage,
            on_stage_complete=progress.update,
        ):
            gamma = comparison.gamma
            case = f"gamma_{gamma}"
            gamma_label = rf"$\gamma={gamma}$"
            policy_data.update(
                {
                    f"{case}_{name}": value
                    for name, value in comparison.policy_arrays.items()
                }
            )
            policy_summary[case] = comparison.policy_summary
            control_data.update(
                {
                    f"{case}_{name}": value
                    for name, value in comparison.control_arrays.items()
                }
            )
            control_summary[case] = comparison.control_summary
            for j, curve in comparison.curves.items():
                curves_by_j[j][gamma_label] = curve

            progress.set_postfix_str(f"gamma={gamma}, saving plot")
            save_convergence_comparison(
                {f"j = {j}": curve for j, curve in comparison.curves.items()},
                output / f"convergence_{case}.png",
                xlabel="Completed outer iterations",
                ylabel="Maximum Bellman optimality residual",
                title=f"{grid_title} ({gamma_label})",
            )
            progress.update(1)

        for j, curves in curves_by_j.items():
            progress.set_postfix_str(f"j={j}, saving plot")
            save_convergence_comparison(
                curves,
                output / f"convergence_j_{j}.png",
                xlabel="Completed outer iterations",
                ylabel="Maximum Bellman optimality residual",
                title=f"{grid_title} ($j={j}$)",
            )
            progress.update(1)

    np.savez_compressed(output / "policy_evaluation.npz", **policy_data)
    write_json(output / "policy_evaluation.json", policy_summary)
    np.savez_compressed(output / "solutions.npz", **control_data)
    write_json(output / "summary.json", control_summary)
    print(output)
    return output


if __name__ == "__main__":
    main()
