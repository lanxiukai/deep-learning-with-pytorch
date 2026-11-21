"""Evaluate a uniform policy and compare control methods on one known grid.

Set J_TRUNCATE_VALUES to the positive sweep counts to compare. One sweep gives
synchronous value iteration. Evaluating each greedy policy to its fixed point
would give exact policy iteration.
"""

import numpy as np
from tqdm import tqdm

from dl_utils.classical_rl.dynamic_programming import (
    evaluate_policy,
    exact_policy_value,
    truncated_policy_iteration,
)
from dl_utils.classical_rl.tabular import gridworld
from dl_utils.filesystem.directories import reset_dir
from dl_utils.filesystem.project_root import infer_project_root
from dl_utils.training.experiment_reporting import write_json

OUTPUT_DIR = infer_project_root() / "output/rl/classical_rl/dynamic_programming"
ROWS = 4
COLS = 4
GAMMA = 0.9
TOLERANCE = 1e-10
MAX_EVALUATION_SWEEPS = 1000
MAX_OUTER_ITERATIONS = 1000
J_TRUNCATE_VALUES = (1, 3, 10, 256)


def evaluate_uniform_policy(mdp, output):
    from dl_utils.plot.curves import save_curve

    policy = np.full((mdp.num_states, mdp.num_actions), 1 / mdp.num_actions)
    exact = exact_policy_value(mdp, policy, GAMMA)
    history, residuals, final_residual = evaluate_policy(
        mdp, policy, GAMMA, max_sweeps=MAX_EVALUATION_SWEEPS, tolerance=TOLERANCE
    )
    errors = np.max(np.abs(history - exact), axis=1)
    np.savez_compressed(
        output / "policy_evaluation.npz",
        P=mdp.P,
        rewards=mdp.rewards,
        terminal=mdp.terminal,
        policy=policy,
        exact=exact,
        history=history,
        residuals=residuals,
    )
    save_curve(
        np.arange(len(history)),
        {
            "Synchronous iterative evaluation": errors,
            "Linear-solve reference": np.zeros_like(errors),
        },
        output / "policy_evaluation.png",
        xlabel="Full policy-evaluation sweeps",
        ylabel="Maximum absolute value error",
        title="Uniform policy evaluation on one fixed grid",
    )
    write_json(
        output / "policy_evaluation.json",
        {
            "sweeps": len(residuals),
            "logical_state_backups": len(residuals)
            * int(np.count_nonzero(~mdp.terminal)),
            "linear_solves": 1,
            "final_bellman_residual": final_residual,
            "max_value_error": float(errors[-1]),
            "residual_error_bound": final_residual / (1 - GAMMA),
        },
    )


def main():
    from dl_utils.plot.curves import save_convergence_comparison, save_metric_comparison

    mdp = gridworld(ROWS, COLS)
    nonterminal_count = int(np.count_nonzero(~mdp.terminal))
    distances = np.array(
        [
            min(r + c, ROWS - 1 - r + COLS - 1 - c)
            for r in range(ROWS)
            for c in range(COLS)
        ]
    )
    reference = -(1 - GAMMA**distances) / (1 - GAMMA)
    output = OUTPUT_DIR
    reset_dir(output)
    summary = {}
    raw = {
        "reference": reference,
        "P": mdp.P,
        "rewards": mdp.rewards,
        "terminal": mdp.terminal,
    }
    curves = {}
    # Count the uniform-policy evaluation, each truncation setting, and final reports.
    total_stages = len(J_TRUNCATE_VALUES) + 2
    with tqdm(total=total_stages, desc="DP experiments", unit="stage") as progress:
        progress.set_postfix_str("Uniform policy evaluation")
        evaluate_uniform_policy(mdp, output)
        progress.update(1)

        for j_truncate in J_TRUNCATE_VALUES:
            method = f"j_{j_truncate}"
            label = f"j = {j_truncate}"
            progress.set_postfix_str(label)
            sweep_history, policy, residual = truncated_policy_iteration(
                mdp,
                j_truncate,
                GAMMA,
                max_outer_iterations=MAX_OUTER_ITERATIONS,
                tolerance=TOLERANCE,
                record_every_sweep=True,
            )
            history = sweep_history[::j_truncate]
            sweep_backups = np.arange(len(sweep_history)) * nonterminal_count
            backup_counts = sweep_backups[::j_truncate]
            outer_iterations = len(history) - 1
            # Full-action lookaheads include the final residual check and policy extraction.
            action_backups = nonterminal_count * (
                len(history) * mdp.num_actions + outer_iterations * (j_truncate - 1)
            )
            policy_value = exact_policy_value(mdp, policy, GAMMA)
            error = np.max(np.abs(sweep_history - reference), axis=1)
            curves[label] = sweep_backups, error
            summary[method] = {
                "j_truncate": j_truncate,
                "outer_iterations": outer_iterations,
                "logical_state_backups": int(backup_counts[-1]),
                "logical_state_action_backups": action_backups,
                "residual_scans": len(history),
                "bellman_residual": residual,
                "max_value_error": float(error[-1]),
                "extracted_policy_error": float(
                    np.max(np.abs(policy_value - reference))
                ),
            }
            raw[f"{method}_values"] = history
            raw[f"{method}_policy"] = policy
            raw[f"{method}_policy_value"] = policy_value
            raw[f"{method}_backups"] = backup_counts
            progress.update(1)

        progress.set_postfix_str("Saving comparison")
        np.savez_compressed(output / "solutions.npz", **raw)
        write_json(output / "summary.json", summary)
        save_convergence_comparison(
            curves,
            output / "convergence_comparison.png",
            xlabel="Logical nonterminal state backups",
            ylabel="Maximum absolute optimal-value error",
            title="Convergence by truncation setting",
            minimum_early_span=nonterminal_count,
        )
        save_metric_comparison(
            {
                f"j = {result['j_truncate']}": {
                    "Outer iterations": result["outer_iterations"],
                    "Nonterminal state-action backups": result[
                        "logical_state_action_backups"
                    ],
                }
                for result in summary.values()
            },
            output / "truncation_comparison.png",
        )
        progress.set_postfix_str("", refresh=False)
        progress.update(1)
    print(output)
    return output


if __name__ == "__main__":
    main()
