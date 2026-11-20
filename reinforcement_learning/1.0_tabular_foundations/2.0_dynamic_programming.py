"""Evaluate a uniform policy and compare control methods on one known grid.

Set J_TRUNCATE_VALUES to the positive sweep counts to compare. One sweep gives
synchronous value iteration. Evaluating each greedy policy to its fixed point
would give exact policy iteration.
"""

from pathlib import Path

import numpy as np
from tqdm import tqdm

from dl_utils.classical_rl.tabular import exact_policy_value, gridworld
from dl_utils.filesystem.project_root import infer_project_root
from dl_utils.training.experiment_reporting import create_run, save_report, write_json

PROJECT_ROOT = infer_project_root()
OUTPUT_DIR = PROJECT_ROOT / "output/rl/classical_rl/dynamic_programming"
ROWS = 4
COLS = 4
GAMMA = 0.9
TOLERANCE = 1e-10
MAX_EVALUATION_SWEEPS = 1000
MAX_OUTER_ITERATIONS = 1000
J_TRUNCATE_VALUES = (1, 3, 10, 256)


def bellman_backup(rewards, continuation, values):
    """Use an old value vector to compute one set of expected return targets."""
    return rewards + continuation @ values


def evaluate_uniform_policy(mdp, output):
    policy = np.full((mdp.num_states, mdp.num_actions), 1 / mdp.num_actions)
    exact = exact_policy_value(mdp, policy, GAMMA)
    rewards = (policy * mdp.expected_rewards).sum(axis=1)  # (S,)
    transition = np.einsum("sa,san->sn", policy, mdp.P)
    continuation = GAMMA * transition * (~mdp.terminal)  # (S, S)
    values = np.zeros(mdp.num_states)
    history, residuals = [values], []
    for _ in range(MAX_EVALUATION_SWEEPS):
        updated = bellman_backup(rewards, continuation, values)
        residual = float(np.max(np.abs(updated - values)))
        values = updated
        history.append(values)
        residuals.append(residual)
        if residual < TOLERANCE:
            break

    history = np.asarray(history)
    errors = np.max(np.abs(history - exact), axis=1)
    final_residual = float(
        np.max(np.abs(bellman_backup(rewards, continuation, values) - values))
    )
    output.mkdir()
    np.savez_compressed(
        output / "values.npz",
        P=mdp.P,
        rewards=mdp.rewards,
        terminal=mdp.terminal,
        policy=policy,
        exact=exact,
        history=history,
        residuals=np.asarray(residuals),
    )
    save_report(
        output,
        {
            "Synchronous iterative evaluation": errors[None, :],
            "Linear-solve reference": np.zeros((1, len(history))),
        },
        steps=np.arange(len(history)),
        xlabel="Full policy-evaluation sweeps",
        ylabel="Maximum absolute value error",
        title="Uniform policy evaluation on one fixed grid",
        metadata={
            "uncertainty": "Deterministic reference calculations with no sampled-run uncertainty"
        },
    )
    write_json(
        output / "summary.json",
        {
            "sweeps": len(residuals),
            "logical_state_backups": len(residuals) * int(np.count_nonzero(~mdp.terminal)),
            "linear_solves": 1,
            "final_bellman_residual": final_residual,
            "max_value_error": float(errors[-1]),
            "residual_error_bound": final_residual / (1 - GAMMA),
        },
    )


def iterate(mdp, j_truncate):
    """Alternate greedy improvement with j_truncate synchronous policy sweeps."""
    states = np.arange(mdp.num_states)
    expected_rewards = mdp.expected_rewards  # (S, A)
    continuation = GAMMA * mdp.P * (~mdp.terminal)  # (S, A, S)
    values = np.zeros(mdp.num_states)
    actions = np.zeros(mdp.num_states, dtype=int)
    history = [values]
    for outer in range(MAX_OUTER_ITERATIONS + 1):
        q = bellman_backup(expected_rewards, continuation, values)
        greedy_actions = q.argmax(axis=1)
        best_values = q[states, greedy_actions]
        # Keep an existing maximizer when actions tie.
        actions = np.where(q[states, actions] == best_values, actions, greedy_actions)
        residual = float(np.max(np.abs(best_values - values)))
        if residual < TOLERANCE or outer == MAX_OUTER_ITERATIONS:
            break

        # The greedy lookahead already supplies the first fixed-policy sweep.
        values = best_values
        policy_rewards = expected_rewards[states, actions]
        policy_continuation = continuation[states, actions]
        for _ in range(1, j_truncate):
            values = bellman_backup(policy_rewards, policy_continuation, values)
        history.append(values)

    policy = np.eye(mdp.num_actions)[actions]
    return np.asarray(history), policy, residual


def main():
    from dl_utils.plot.curves import save_metric_comparison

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
    output = create_run(
        OUTPUT_DIR,
        {
            "rows": ROWS,
            "cols": COLS,
            "gamma": GAMMA,
            "tolerance": TOLERANCE,
            "evaluation_policy": "uniform",
            "max_evaluation_sweeps": MAX_EVALUATION_SWEEPS,
            "max_outer_iterations": MAX_OUTER_ITERATIONS,
            "j_truncate_values": J_TRUNCATE_VALUES,
            "analytic_reference": "Discounted -1 rewards for Manhattan distance to nearest terminal",
            "randomness": "None. Policy ties keep the previous maximizing action.",
        },
        sources=[
            Path(__file__).resolve().relative_to(PROJECT_ROOT),
            Path("dl_utils/classical_rl/__init__.py"),
            Path("dl_utils/classical_rl/tabular.py"),
            Path("dl_utils/plot/curves.py"),
            Path("dl_utils/training/experiment_reporting.py"),
        ],
        project_root=PROJECT_ROOT,
    )
    summary, raw = (
        {},
        {
            "reference": reference,
            "P": mdp.P,
            "rewards": mdp.rewards,
            "terminal": mdp.terminal,
        },
    )
    # Count the uniform-policy evaluation, each truncation setting, and final reports.
    total_stages = len(J_TRUNCATE_VALUES) + 2
    with tqdm(total=total_stages, desc="DP experiments", unit="stage") as progress:
        progress.set_postfix_str("Uniform policy evaluation")
        evaluate_uniform_policy(mdp, output / "policy_evaluation")
        progress.update(1)

        for j_truncate in J_TRUNCATE_VALUES:
            method = f"j_{j_truncate}"
            label = f"j = {j_truncate}"
            progress.set_postfix_str(label)
            history, policy, residual = iterate(mdp, j_truncate)
            outer_iterations = len(history) - 1
            backup_counts = np.arange(len(history)) * j_truncate * nonterminal_count
            # Full-action lookaheads include the final residual check and policy extraction.
            action_backups = nonterminal_count * (
                len(history) * mdp.num_actions + outer_iterations * (j_truncate - 1)
            )
            policy_value = exact_policy_value(mdp, policy, GAMMA)
            error = np.max(np.abs(history - reference), axis=1)
            save_report(
                output,
                {label: error[None, :]},
                steps=backup_counts,
                xlabel="Logical nonterminal state backups",
                ylabel="Maximum absolute optimal-value error",
                title=f"Truncated policy iteration ({label})",
                name=method,
                metadata={
                    "uncertainty": "One deterministic solve, no sampling dispersion",
                    "cost": "Each outer round performs j synchronous value updates per nonterminal state.",
                    "residual_scans": len(history),
                },
            )
            summary[method] = {
                "j_truncate": j_truncate,
                "outer_iterations": outer_iterations,
                "logical_state_backups": int(backup_counts[-1]),
                "logical_state_action_backups": action_backups,
                "residual_scans": len(history),
                "bellman_residual": residual,
                "max_value_error": float(error[-1]),
                "extracted_policy_error": float(np.max(np.abs(policy_value - reference))),
            }
            raw[f"{method}_values"] = history
            raw[f"{method}_policy"] = policy
            raw[f"{method}_policy_value"] = policy_value
            raw[f"{method}_backups"] = backup_counts
            progress.update(1)

        progress.set_postfix_str("Saving comparison")
        np.savez_compressed(output / "solutions.npz", **raw)
        write_json(output / "summary.json", summary)
        write_json(output / "seeds.json", [])
        save_metric_comparison(
            {
                f"j = {result['j_truncate']}": {
                    "Outer iterations": result["outer_iterations"],
                    "Nonterminal state-action backups": result["logical_state_action_backups"],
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
