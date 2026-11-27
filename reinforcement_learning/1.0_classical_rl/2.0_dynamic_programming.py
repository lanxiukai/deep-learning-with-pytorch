"""Compare truncated policy iteration (Math-RL Algorithm 4.3) on a slippery grid.

Each round evaluates the current policy for j sweeps, then improves it greedily.
Policy index zero records the evaluated initial policy and its optimality residual.
"""

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

from dl_utils.classical_rl.dynamic_programming import (
    exact_policy_value,
    truncated_policy_iteration_history,
)
from dl_utils.classical_rl.rl_math import initial_policy_table
from dl_utils.classical_rl.tabular import TabularMDP, action_model, gridworld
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


def tpi_backup_counts(
    mdp: TabularMDP,
    j_truncate: int,
    outer_iterations: int,
    *,
    initial_policy: ArrayLike | None = None,
) -> tuple[NDArray, int]:
    """Count nonterminal backups through the given policy index.

    Each initial-policy sweep counts one logical action backup per supported
    state-action pair. Subsequent fixed-policy sweeps use one action per state.
    """
    states = mdp.num_nonterminal_states
    policy = initial_policy_table((mdp.num_states, mdp.num_actions), initial_policy)
    initial_action_backups = j_truncate * int(np.count_nonzero(policy[~mdp.terminal]))
    state_backups = np.arange(1, outer_iterations + 2) * j_truncate * states
    # All actions at K + 1 boundaries, including the final one
    greedy_action_backups = (outer_iterations + 1) * mdp.num_actions
    # One selected action per remaining sweep in each round
    fixed_policy_sweeps = outer_iterations * (j_truncate - 1)
    return state_backups, initial_action_backups + states * (
        greedy_action_backups + fixed_policy_sweeps
    )


def compare_truncations(
    mdp: TabularMDP,
    gamma_values: Sequence[float],
    j_truncate_values: Sequence[int],
    *,
    initial_policy: ArrayLike | None = None,
    max_outer_iterations: int | None = None,
    residual_tolerance: float | None = None,
) -> tuple[
    dict[str, NDArray],
    dict[str, dict[str, dict[str, int | float | None]]],
    dict[float, dict[int, tuple[NDArray, NDArray]]],
]:
    """Compare truncation lengths by their outer-iteration Bellman residuals.

    Return solution arrays (including reference and policy values), run summaries,
    and residual curves for each discount.
    """
    # P, rewards: (S, A, S) [state, action, next state], terminal: (S,)
    policy_0 = initial_policy_table((mdp.num_states, mdp.num_actions), initial_policy)
    solutions = {
        "P": mdp.P,
        "rewards": mdp.rewards,
        "terminal": mdp.terminal,
        "initial_policy": policy_0,
    }
    summaries, curves = {}, {}
    one_hot_actions = np.eye(mdp.num_actions)  # (A, A) [selected action, action]
    for gamma in gamma_values:
        case = f"gamma_{gamma}"
        model = action_model(mdp, gamma)  # rewards (S, A), continuation (S, A, S)
        # Value iteration (j = 1, default tolerance), reference_actions: (S,)
        _, reference_actions, _ = truncated_policy_iteration_history(
            model, 1, initial_policy=policy_0
        )
        reference_policy = one_hot_actions[reference_actions]  # (S, A) [state, action]
        reference = exact_policy_value(mdp, reference_policy, gamma)  # (S,)
        solutions[f"{case}_reference"] = reference
        summaries[case], curves[gamma] = {}, {}

        for j in j_truncate_values:
            # values: (K + 1, S), actions: (S,), residuals: (K + 1,)
            values, actions, residuals = truncated_policy_iteration_history(
                model,
                j,
                initial_policy=policy_0,
                max_outer_iterations=max_outer_iterations,
                residual_tolerance=residual_tolerance,
            )
            rounds = len(values) - 1  # Improvements since the initial evaluation.
            # backups: (K + 1,), action_backups: scalar
            backups, action_backups = tpi_backup_counts(
                mdp, j, rounds, initial_policy=policy_0
            )
            policy = one_hot_actions[actions]  # (S, A)
            policy_value = exact_policy_value(mdp, policy, gamma)  # (S,) [exact v_pi]
            # (outer round indices, residuals), both (K + 1,)
            curves[gamma][j] = (np.arange(rounds + 1), residuals)

            method = f"j_{j}"
            summaries[case][method] = {
                "j_truncate": j,
                "outer_iterations": rounds,
                "logical_state_backups": int(backups[-1]),
                "logical_state_action_backups": action_backups,
                "bellman_residual": float(residuals[-1]),
                "residual_tolerance": residual_tolerance,
            }
            prefix = f"{case}_{method}"
            solutions[f"{prefix}_values"] = values
            solutions[f"{prefix}_policy"] = policy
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
