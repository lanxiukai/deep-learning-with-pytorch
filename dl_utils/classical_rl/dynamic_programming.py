"""Synchronous policy evaluation and truncated policy iteration for finite MDPs."""

import numpy as np
from numpy.typing import NDArray

from dl_utils.classical_rl.tabular import TabularMDP


def bellman_backup(rewards: NDArray, continuation: NDArray, values: NDArray) -> NDArray:
    """Use an old value vector to compute one set of expected return targets."""
    return rewards + continuation @ values


def policy_evaluation(
    mdp: TabularMDP,
    policy: NDArray,
    gamma: float,
    *,
    max_sweeps: int,
) -> tuple[NDArray, NDArray, float]:
    """Return value history, sweep residuals, and the final fixed-policy residual."""
    rewards = (policy * mdp.expected_rewards).sum(axis=1)  # (S,)
    transition = np.einsum("sa,san->sn", policy, mdp.P)
    continuation = gamma * transition * (~mdp.terminal)  # (S, S)
    values = np.zeros(mdp.num_states)
    history, residuals = [values], []
    for _ in range(max_sweeps):
        updated = bellman_backup(rewards, continuation, values)
        residuals.append(float(np.max(np.abs(updated - values))))
        values = updated
        history.append(values)

    final_residual = float(
        np.max(np.abs(bellman_backup(rewards, continuation, values) - values))
    )
    return np.asarray(history), np.asarray(residuals), final_residual


def exact_policy_value(mdp: TabularMDP, policy: NDArray, gamma: float) -> NDArray:
    """Solve policy evaluation, masking all continuation into terminal states.

    gamma=1 is supported for proper episodic policies; singular continuing
    systems raise NumPy's LinAlgError instead of manufacturing a solution.
    """
    policy = np.asarray(policy, dtype=float)
    transition = np.einsum("sa,san->sn", policy, mdp.P)
    transition = transition * (~mdp.terminal)[None, :]
    reward = (policy * mdp.expected_rewards).sum(axis=1)
    return np.linalg.solve(np.eye(mdp.num_states) - gamma * transition, reward)


def policy_improvement(
    action_values: NDArray, previous_actions: NDArray
) -> tuple[NDArray, NDArray]:
    """Return greedy actions and their values, keeping previous actions on ties."""
    states = np.arange(action_values.shape[0])
    greedy_actions = action_values.argmax(axis=1)
    best_values = action_values[states, greedy_actions]
    actions = np.where(
        action_values[states, previous_actions] == best_values,
        previous_actions,
        greedy_actions,
    )
    return actions, best_values


def truncated_policy_iteration(
    mdp: TabularMDP,
    j_truncate: int,
    gamma: float,
    *,
    max_outer_iterations: int,
    residual_tolerance: float | None = None,
    record_every_sweep: bool = False,
) -> tuple[NDArray, NDArray, float]:
    """Return value snapshots, a greedy policy, and the final optimality residual.

    Check the optional optimality residual tolerance at outer boundaries.
    Record values after each outer round or, with record_every_sweep, every sweep.
    """
    states = np.arange(mdp.num_states)
    expected_rewards = mdp.expected_rewards  # (S, A)
    continuation = gamma * mdp.P * (~mdp.terminal)  # (S, A, S)
    values = np.zeros(mdp.num_states)
    actions = np.zeros(mdp.num_states, dtype=int)
    history = [values]
    for outer in range(max_outer_iterations + 1):
        q = bellman_backup(expected_rewards, continuation, values)
        actions, best_values = policy_improvement(q, actions)
        residual = float(np.max(np.abs(best_values - values)))
        if outer == max_outer_iterations or (
            residual_tolerance is not None and residual <= residual_tolerance
        ):
            break

        # The greedy lookahead already supplies the first fixed-policy sweep.
        values = best_values
        history.append(values)
        policy_rewards = expected_rewards[states, actions]
        policy_continuation = continuation[states, actions]
        for _ in range(1, j_truncate):
            values = bellman_backup(policy_rewards, policy_continuation, values)
            history.append(values)

    policy = np.eye(mdp.num_actions)[actions]
    stride = 1 if record_every_sweep else j_truncate
    return np.asarray(history[::stride]), policy, residual
