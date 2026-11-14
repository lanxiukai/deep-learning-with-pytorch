"""Evaluate one uniform grid policy by a linear solve and synchronous backups.

Input: a known finite grid MDP, discount and numerical tolerance. Output:
value/residual histories, exact reference, logical model-backup counts and
source evidence. Deterministic CPU calculation; no dataset or random trials.
"""

from pathlib import Path

import numpy as np

from dl_utils.classical_rl.tabular import exact_policy_value, gridworld
from dl_utils.filesystem.project_root import infer_project_root
from dl_utils.training.experiment_reporting import create_run, save_report, write_json

PROJECT_ROOT = infer_project_root()
OUTPUT_DIR = PROJECT_ROOT / "output/reinforcement_learning/policy_evaluation"
ROWS = 4
COLS = 4
GAMMA = 0.9
TOLERANCE = 1e-10
MAX_SWEEPS = 1000


def main():
    if not 0 <= GAMMA < 1 or TOLERANCE <= 0 or MAX_SWEEPS < 1:
        raise ValueError(
            "Require a discounted task, positive tolerance and sweep budget."
        )
    mdp = gridworld(ROWS, COLS)
    policy = np.full((mdp.num_states, mdp.num_actions), 1 / mdp.num_actions)
    exact = exact_policy_value(mdp, policy, GAMMA)
    values = np.zeros(mdp.num_states)
    history, residuals = [values.copy()], []
    # Synchronous evaluation reads the complete previous vector at every sweep.
    for _ in range(MAX_SWEEPS):
        q = (
            mdp.P
            * (
                mdp.rewards
                + GAMMA * (~mdp.terminal)[None, None, :] * values[None, None, :]
            )
        ).sum(axis=2)
        updated = (policy * q).sum(axis=1)
        updated[mdp.terminal] = 0
        residual = float(np.max(np.abs(updated - values)))
        residuals.append(residual)
        values = updated
        history.append(values.copy())
        if residual < TOLERANCE:
            break
    else:
        raise RuntimeError("Policy evaluation did not reach its configured tolerance.")
    history = np.asarray(history)
    final_q = (
        mdp.P
        * (mdp.rewards + GAMMA * (~mdp.terminal)[None, None, :] * values[None, None, :])
    ).sum(axis=2)
    final_residual = float(np.max(np.abs((policy * final_q).sum(axis=1) - values)))
    output = create_run(
        OUTPUT_DIR,
        {
            "rows": ROWS,
            "cols": COLS,
            "gamma": GAMMA,
            "tolerance": TOLERANCE,
            "max_sweeps": MAX_SWEEPS,
            "policy": policy,
            "randomness": "None: deterministic known-model evaluation",
        },
        sources=[
            Path(__file__).resolve().relative_to(PROJECT_ROOT),
            Path("dl_utils/classical_rl/__init__.py"),
            Path("dl_utils/classical_rl/tabular.py"),
            Path("dl_utils/training/experiment_reporting.py"),
        ],
        project_root=PROJECT_ROOT,
    )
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
    steps = np.arange(len(history))
    save_report(
        output,
        {
            "Synchronous iterative evaluation": np.max(np.abs(history - exact), axis=1)[
                None, :
            ],
            "Linear-solve reference": np.zeros((1, len(history))),
        },
        steps=steps,
        xlabel="Full policy-evaluation sweeps",
        ylabel="Maximum absolute value error",
        title="Uniform policy evaluation on one fixed grid",
        metadata={
            "uncertainty": "Deterministic reference calculations; no sampled-run uncertainty"
        },
    )
    write_json(
        output / "summary.json",
        {
            "sweeps": len(history) - 1,
            "logical_state_backups": (len(history) - 1) * int((~mdp.terminal).sum()),
            "linear_solves": 1,
            "final_bellman_residual": final_residual,
            "max_value_error": float(np.max(np.abs(values - exact))),
            "residual_error_bound": final_residual / (1 - GAMMA),
        },
    )
    write_json(output / "seeds.json", [])
    print(output)
    return output


if __name__ == "__main__":
    main()
