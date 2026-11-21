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

from dl_utils.classical_rl.dynamic_programming import (
    action_model,
    bellman_backup,
    evaluate_policy_to_convergence,
    exact_policy_value,
    policy_model,
    solve_policy_value,
    truncated_policy_iteration,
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


def evaluate_uniform_policy(
    policy, rewards, masked_transition, *, gamma, nonterminal_count
):
    """Compare iterative and linear solutions of the same fixed-policy equation."""
    continuation = gamma * masked_transition
    exact = solve_policy_value(rewards, continuation)
    history, residuals, final_residual = evaluate_policy_to_convergence(
        rewards, continuation, np.zeros_like(rewards)
    )
    data = {
        "policy": policy,
        "exact": exact,
        "history": np.asarray(history),
        "residuals": np.asarray(residuals),
    }
    summary = {
        "sweeps": len(residuals),
        "logical_state_backups": len(residuals) * nonterminal_count,
        "linear_solves": 1,
        "final_bellman_residual": final_residual,
        "max_value_error": float(np.max(np.abs(history[-1] - exact))),
        "residual_error_bound": final_residual / (1 - gamma),
    }
    return data, summary


def compare_truncations(mdp, gamma, progress):
    """Compare truncation lengths using value iteration to find a reference policy."""
    action_rewards, action_continuation = action_model(mdp, gamma)
    nonterminal_count = int(np.count_nonzero(~mdp.terminal))
    # Evaluate the greedy policy from a separate value-iteration solve.
    _, reference_policy, _ = truncated_policy_iteration(mdp, 1, gamma)
    reference_values = exact_policy_value(mdp, reference_policy, gamma)
    arrays, summary, curves = {"reference": reference_values}, {}, {}
    for j_truncate in J_TRUNCATE_VALUES:
        method = f"j_{j_truncate}"
        label = f"j = {j_truncate}"
        progress.set_postfix_str(f"gamma={gamma}, {label}")
        sweep_history, policy, optimality_residual = truncated_policy_iteration(
            mdp,
            j_truncate,
            gamma,
            max_outer_iterations=MAX_OUTER_ITERATIONS,
            residual_tolerance=DELTA,
            record_every_sweep=True,
        )
        # One outer round completes j_truncate sweeps. Index 0 is the initial table.
        outer_history = sweep_history[::j_truncate]
        completed_rounds = np.arange(len(outer_history))
        completed_sweeps = completed_rounds * j_truncate
        backup_counts = completed_sweeps * nonterminal_count
        outer_iterations = len(outer_history) - 1
        greedy_lookaheads = len(outer_history)  # At v_0 and after each round.
        fixed_policy_sweeps = outer_iterations * (j_truncate - 1)
        action_backups = nonterminal_count * (
            greedy_lookaheads * mdp.num_actions + fixed_policy_sweeps
        )
        policy_value = exact_policy_value(mdp, policy, gamma)
        # Use each column of (S, T) as a separate value vector, with T recorded tables.
        q_history = bellman_backup(
            action_rewards[..., None], action_continuation, sweep_history.T
        )  # (S, A, T)
        greedy_history = q_history.max(axis=1).T  # (T, S)
        residual_history = np.max(np.abs(greedy_history - sweep_history), axis=1)
        curves[j_truncate] = (completed_rounds, residual_history[::j_truncate])
        summary[method] = {
            "j_truncate": j_truncate,
            "outer_iterations": outer_iterations,
            "logical_state_backups": int(backup_counts[-1]),
            "logical_state_action_backups": action_backups,
            "bellman_residual": optimality_residual,
            "residual_tolerance": DELTA,
            "max_value_error": float(
                np.max(np.abs(outer_history[-1] - reference_values))
            ),
            "extracted_policy_error": float(
                np.max(np.abs(policy_value - reference_values))
            ),
        }
        arrays[f"{method}_values"] = outer_history
        arrays[f"{method}_policy"] = policy
        arrays[f"{method}_policy_value"] = policy_value
        arrays[f"{method}_backups"] = backup_counts
        arrays[f"{method}_bellman_residuals"] = residual_history
        progress.update(1)

    return arrays, summary, curves


def main():
    from dl_utils.plot.curves import save_convergence_comparison

    mdp = gridworld(ROWS, COLS, slip_probability=SLIP_PROBABILITY)
    uniform_policy = np.full((mdp.num_states, mdp.num_actions), 1 / mdp.num_actions)
    uniform_rewards, uniform_masked_transition = policy_model(mdp, uniform_policy)
    nonterminal_count = int(np.count_nonzero(~mdp.terminal))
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
        for gamma in GAMMA_VALUES:
            case = f"gamma_{gamma}"
            gamma_label = rf"$\gamma={gamma}$"
            progress.set_postfix_str(f"gamma={gamma}, uniform policy evaluation")
            data, summary = evaluate_uniform_policy(
                uniform_policy,
                uniform_rewards,
                uniform_masked_transition,
                gamma=gamma,
                nonterminal_count=nonterminal_count,
            )
            policy_data.update(
                {f"{case}_{name}": value for name, value in data.items()}
            )
            policy_summary[case] = summary
            progress.update(1)

            data, summary, curves = compare_truncations(mdp, gamma, progress)
            control_data.update(
                {f"{case}_{name}": value for name, value in data.items()}
            )
            control_summary[case] = summary
            for j, curve in curves.items():
                curves_by_j[j][gamma_label] = curve

            progress.set_postfix_str(f"gamma={gamma}, saving plot")
            save_convergence_comparison(
                {f"j = {j}": curve for j, curve in curves.items()},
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
