"""Compare truncated policy iteration (Math-RL Algorithm 4.3) on a slippery grid.

Start at v_0 = 0, improve to pi_1, then alternate j sweeps of fixed-policy
evaluation with greedy improvement. J_TRUNCATE_VALUES sets the sweep counts.
One sweep gives synchronous value iteration. Evaluating each policy to its
fixed point would give exact policy iteration.

For each discount, compare uniform-policy evaluation with its linear solution
and plot the optimality residual of each control run at outer boundaries.
DELTA and MAX_OUTER_ITERATIONS govern the plotted runs. Fixed-policy evaluation
and the reference value iteration use a residual tolerance of 1e-12.
"""

import numpy as np
from tqdm import tqdm

from dl_utils.classical_rl.dynamic_programming import (
    compare_policy_evaluation,
    compare_truncations,
    policy_model,
)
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
    uniform_policy = np.full((mdp.num_states, mdp.num_actions), 1 / mdp.num_actions)
    uniform_rewards, uniform_masked_transition = policy_model(mdp, uniform_policy)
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

        def show_truncation(gamma: float, j_truncate: int) -> None:
            progress.set_postfix_str(f"gamma={gamma}, j = {j_truncate}")

        def save_residual_plot(
            curves: dict[str, tuple[np.ndarray, np.ndarray]], case: str, label: str
        ) -> None:
            progress.set_postfix_str(f"saving {case} plot")
            save_convergence_comparison(
                curves,
                output / f"convergence_{case}.png",
                xlabel="Completed outer iterations",
                ylabel="Maximum Bellman optimality residual",
                title=f"{grid_title} ({label})",
            )
            progress.update(1)

        for gamma in GAMMA_VALUES:
            case = f"gamma_{gamma}"
            gamma_label = rf"$\gamma={gamma}$"
            progress.set_postfix_str(f"gamma={gamma}, uniform policy evaluation")
            policy_arrays, policy_summary[case] = compare_policy_evaluation(
                uniform_policy,
                uniform_rewards,
                uniform_masked_transition,
                gamma=gamma,
                nonterminal_count=mdp.num_nonterminal_states,
            )
            progress.update(1)

            control_arrays, control_summary[case], curves = compare_truncations(
                mdp,
                gamma,
                J_TRUNCATE_VALUES,
                max_outer_iterations=MAX_OUTER_ITERATIONS,
                residual_tolerance=DELTA,
                on_stage_start=show_truncation,
                on_stage_complete=progress.update,
            )
            for archive, arrays in (
                (policy_data, policy_arrays),
                (control_data, control_arrays),
            ):
                archive.update(
                    {f"{case}_{name}": value for name, value in arrays.items()}
                )
            for j, curve in curves.items():
                curves_by_j[j][gamma_label] = curve

            save_residual_plot(
                {f"j = {j}": curve for j, curve in curves.items()}, case, gamma_label
            )

        for j, curves in curves_by_j.items():
            save_residual_plot(curves, f"j_{j}", f"$j={j}$")

    np.savez_compressed(
        output / "policy_evaluation.npz", allow_pickle=False, **policy_data
    )
    write_json(output / "policy_evaluation.json", policy_summary)
    np.savez_compressed(output / "solutions.npz", allow_pickle=False, **control_data)
    write_json(output / "summary.json", control_summary)
    print(output)
    return output


if __name__ == "__main__":
    main()
