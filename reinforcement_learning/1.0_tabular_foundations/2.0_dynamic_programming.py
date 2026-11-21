"""Compare truncated policy iteration (Math-RL Algorithm 4.3) on a slippery grid.

Start at v_0 = 0, choose pi_1 greedily, then alternate j evaluation sweeps
with greedy improvement. Record the value and its optimality residual at
v_0 and after each completed outer iteration.
"""

import numpy as np

from dl_utils.classical_rl import dynamic_programming as dp
from dl_utils.classical_rl.tabular import TabularMDP, gridworld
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


def compare_truncations(mdp: TabularMDP):
    """Compare each truncation length with the value-iteration reference at its discount."""
    solutions = {"P": mdp.P, "rewards": mdp.rewards, "terminal": mdp.terminal}
    summaries, curves = {}, {}
    for gamma in GAMMA_VALUES:
        case = f"gamma_{gamma}"
        model = dp.action_model(mdp, gamma)
        _, reference_actions, _ = dp.truncated_policy_iteration_history(model, 1)
        reference = dp.exact_value_for_actions(model, reference_actions)
        solutions[f"{case}_reference"] = reference
        summaries[case], curves[gamma] = {}, {}

        for j in J_TRUNCATE_VALUES:
            values, actions, residuals = dp.truncated_policy_iteration_history(
                model,
                j,
                max_outer_iterations=MAX_OUTER_ITERATIONS,
                residual_tolerance=DELTA,
            )
            rounds = len(values) - 1
            backups, action_backups = dp.tpi_backup_counts(mdp, j, rounds)
            policy_value = dp.exact_value_for_actions(model, actions)
            curves[gamma][j] = (np.arange(rounds + 1), residuals)

            method = f"j_{j}"
            summaries[case][method] = {
                "j_truncate": j,
                "outer_iterations": rounds,
                "logical_state_backups": int(backups[-1]),
                "logical_state_action_backups": action_backups,
                "bellman_residual": float(residuals[-1]),
                "residual_tolerance": DELTA,
                "max_value_error": float(
                    dp.max_value_difference(values[-1], reference)
                ),
                "extracted_policy_error": float(
                    dp.max_value_difference(policy_value, reference)
                ),
            }
            prefix = f"{case}_{method}"
            solutions[f"{prefix}_values"] = values
            solutions[f"{prefix}_policy"] = np.eye(mdp.num_actions)[actions]  # (S, A)
            solutions[f"{prefix}_policy_value"] = policy_value
            solutions[f"{prefix}_backups"] = backups
            solutions[f"{prefix}_bellman_residuals"] = residuals

    return solutions, summaries, curves


def _save_residual_plot(
    case: str, label: str, curves: dict[str, tuple[np.ndarray, np.ndarray]]
) -> None:
    from dl_utils.plot.curves import save_convergence_comparison

    grid = f"{ROWS}x{COLS} grid with {100 * SLIP_PROBABILITY:g}% side slip"
    save_convergence_comparison(
        curves,
        OUTPUT_DIR / f"convergence_{case}.png",
        xlabel="Completed outer iterations",
        ylabel="Maximum Bellman optimality residual",
        title=f"{grid} ({label})",
    )


def main():
    mdp = gridworld(ROWS, COLS, slip_probability=SLIP_PROBABILITY)
    reset_dir(OUTPUT_DIR)
    solutions, summaries, curves_by_gamma = compare_truncations(mdp)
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
