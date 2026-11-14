"""Compare VI, PI, truncated PI and cyclic asynchronous VI on one known grid.

The discounted shortest-path values give an independent analytic reference.
Save explicit backup histories, extracted-policy values, costs and plots.
All calculations are deterministic CPU model queries, not learning runs.
"""

from pathlib import Path

import numpy as np

from dl_utils.classical_rl.tabular import exact_policy_value, gridworld
from dl_utils.filesystem.project_root import infer_project_root
from dl_utils.training.experiment_reporting import create_run, save_report, write_json

PROJECT_ROOT = infer_project_root()
OUTPUT_DIR = PROJECT_ROOT / "output/reinforcement_learning/dynamic_programming"
ROWS = 4
COLS = 4
GAMMA = 0.9
TOLERANCE = 1e-10
MAX_SWEEPS = 1000
TRUNCATED_SWEEPS = 3


def main():
    if not 0 <= GAMMA < 1 or TOLERANCE <= 0 or MAX_SWEEPS < 1 or TRUNCATED_SWEEPS < 1:
        raise ValueError("Require discount <1 and positive tolerances/budgets.")
    mdp = gridworld(ROWS, COLS)
    nonterminal = np.flatnonzero(~mdp.terminal)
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
            "max_sweeps": MAX_SWEEPS,
            "truncated_sweeps": TRUNCATED_SWEEPS,
            "analytic_reference": "Discounted -1 rewards for Manhattan distance to nearest terminal",
            "randomness": "None; cyclic asynchronous order and deterministic policy ties",
        },
        sources=[
            Path(__file__).resolve().relative_to(PROJECT_ROOT),
            Path("dl_utils/classical_rl/__init__.py"),
            Path("dl_utils/classical_rl/tabular.py"),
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
    for method in (
        "value_iteration",
        "policy_iteration",
        "truncated_policy_iteration",
        "asynchronous_vi",
    ):
        values = np.zeros(mdp.num_states)
        policy = np.full((mdp.num_states, mdp.num_actions), 1 / mdp.num_actions)
        histories, backup_counts = [values.copy()], [0]
        backups = 0
        residual_scans = 0
        for outer in range(MAX_SWEEPS):
            if method == "policy_iteration":
                # Evaluate the current policy fully before a stable greedy improvement.
                for _ in range(MAX_SWEEPS):
                    q = (
                        mdp.P
                        * (
                            mdp.rewards
                            + GAMMA
                            * (~mdp.terminal)[None, None, :]
                            * values[None, None, :]
                        )
                    ).sum(axis=2)
                    updated = (policy * q).sum(axis=1)
                    backups += len(nonterminal)
                    difference = np.max(np.abs(updated - values))
                    values = updated
                    histories.append(values.copy())
                    backup_counts.append(backups)
                    if difference < TOLERANCE:
                        break
                else:
                    raise RuntimeError("PI evaluation exhausted its inner budget.")
                q = (
                    mdp.P
                    * (
                        mdp.rewards
                        + GAMMA * (~mdp.terminal)[None, None, :] * values[None, None, :]
                    )
                ).sum(axis=2)
                old_actions = policy.argmax(axis=1)
                actions = q.argmax(axis=1)
                # Keep an existing maximizer to avoid equivalent-policy oscillation.
                keep = (
                    q[np.arange(mdp.num_states), old_actions] >= q.max(axis=1) - 1e-12
                )
                actions[keep] = old_actions[keep]
                improved = np.eye(mdp.num_actions)[actions]
                stable = np.array_equal(improved, policy)
                policy = improved
                backups += len(nonterminal)
                histories.append(values.copy())
                backup_counts.append(backups)
                if stable:
                    break
            elif method == "asynchronous_vi":
                # Each state immediately sees earlier updates from this coverage cycle.
                for state in nonterminal:
                    q_state = (
                        mdp.P[state]
                        * (mdp.rewards[state] + GAMMA * (~mdp.terminal) * values)
                    ).sum(axis=1)
                    values[state] = q_state.max()
                    backups += 1
            else:
                q = (
                    mdp.P
                    * (
                        mdp.rewards
                        + GAMMA * (~mdp.terminal)[None, None, :] * values[None, None, :]
                    )
                ).sum(axis=2)
                policy = np.eye(mdp.num_actions)[q.argmax(axis=1)]
                if method == "value_iteration":
                    values = q.max(axis=1)
                    backups += len(nonterminal)
                else:
                    # Truncated PI greedifies first, then makes m fixed-policy backups.
                    backups += len(nonterminal)  # Explicit policy-improvement backup.
                    for _ in range(TRUNCATED_SWEEPS):
                        q = (
                            mdp.P
                            * (
                                mdp.rewards
                                + GAMMA
                                * (~mdp.terminal)[None, None, :]
                                * values[None, None, :]
                            )
                        ).sum(axis=2)
                        values = (policy * q).sum(axis=1)
                        backups += len(nonterminal)
            histories.append(values.copy())
            backup_counts.append(backups)
            q = (
                mdp.P
                * (
                    mdp.rewards
                    + GAMMA * (~mdp.terminal)[None, None, :] * values[None, None, :]
                )
            ).sum(axis=2)
            residual_scans += 1
            residual = float(np.max(np.abs(q.max(axis=1) - values)))
            if method != "policy_iteration" and residual < TOLERANCE:
                policy = np.eye(mdp.num_actions)[q.argmax(axis=1)]
                break
        else:
            raise RuntimeError(f"{method} exhausted its convergence budget.")
        history = np.asarray(histories)
        q = (
            mdp.P
            * (
                mdp.rewards
                + GAMMA * (~mdp.terminal)[None, None, :] * values[None, None, :]
            )
        ).sum(axis=2)
        residual_scans += 1
        policy_value = exact_policy_value(mdp, policy, GAMMA)
        error = np.max(np.abs(history - reference), axis=1)
        save_report(
            output,
            {method: error[None, :]},
            steps=np.asarray(backup_counts),
            xlabel="Logical nonterminal model-state backups",
            ylabel="Maximum absolute optimal-value error",
            title=method.replace("_", " ").title(),
            name=method,
            metadata={
                "uncertainty": "One deterministic solve, no sampling dispersion",
                "cost": "Counts nonterminal expectation/maximization backups; residual-check scans recorded separately",
                "residual_scans": residual_scans,
            },
        )
        summary[method] = {
            "outer_iterations": outer + 1,
            "logical_state_backups": backups,
            "residual_scans": residual_scans,
            "bellman_residual": float(np.max(np.abs(q.max(axis=1) - values))),
            "max_value_error": float(np.max(np.abs(values - reference))),
            "extracted_policy_error": float(np.max(np.abs(policy_value - reference))),
        }
        raw[f"{method}_values"] = history
        raw[f"{method}_policy"] = policy
        raw[f"{method}_policy_value"] = policy_value
        raw[f"{method}_backups"] = np.asarray(backup_counts)
    np.savez_compressed(output / "solutions.npz", **raw)
    write_json(output / "summary.json", summary)
    write_json(output / "seeds.json", [])
    print(output)
    return output


if __name__ == "__main__":
    main()
