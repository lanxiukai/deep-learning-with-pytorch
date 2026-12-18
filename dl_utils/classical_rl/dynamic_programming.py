"""Synchronous policy evaluation and truncated policy iteration for finite MDPs."""

import numpy as np
from numpy.typing import ArrayLike, NDArray

from dl_utils.classical_rl.rl_math import initial_policy_table, max_value_difference
from dl_utils.classical_rl.tabular import (
    TabularMDP,
    average_action_model,
    policy_model,
    select_action_model,
)

_DEFAULT_RESIDUAL_TOLERANCE = 1e-12


def bellman_backup(rewards: NDArray, continuation: NDArray, values: NDArray) -> NDArray:
    """Apply r + C @ v, where C already includes the discount and terminal mask."""
    return rewards + continuation @ values


def policy_evaluation(
    rewards: NDArray,
    continuation: NDArray,
    initial_values: NDArray,
    *,
    j_truncate: int = 1,
) -> NDArray:
    """Return the value after j_truncate synchronous backups under a fixed policy."""
    # rewards, initial_values: (S,) [state]
    # continuation: (S, S) [state, next state]
    values = initial_values
    for _ in range(j_truncate):
        # (S,) + (S, S) @ (S,) -> (S,)
        values = bellman_backup(rewards, continuation, values)
    return values


def solve_policy_value(rewards: NDArray, continuation: NDArray) -> NDArray:
    """Solve the fixed-policy Bellman equation."""
    # rewards: (S,), continuation: (S, S) [state, next state]
    # v = rewards + continuation @ v
    # (I - continuation) @ v = rewards, I = np.eye(S)
    return np.linalg.solve(np.eye(rewards.shape[0]) - continuation, rewards)  # (S,)


def exact_policy_value(mdp: TabularMDP, policy: NDArray, gamma: float) -> NDArray:
    """Solve for v_pi from an (S, A) policy table, including one-hot policies.

    Proper episodic policies support gamma=1. A singular Bellman system raises
    NumPy's LinAlgError.
    """
    rewards, masked_transition = policy_model(mdp, np.asarray(policy, dtype=float))
    return solve_policy_value(rewards, gamma * masked_transition)


def policy_improvement(
    expected_rewards: NDArray,
    action_continuation: NDArray,
    values: NDArray,
    previous_actions: NDArray | None = None,
) -> tuple[NDArray, NDArray]:
    """Return greedy actions and values, preserving previous maximizers."""
    # expected_rewards: (S, A) [state, action]
    # action_continuation: (S, A, S) [state, action, next state]
    # values: (S,) [next state]
    # previous_actions: (S,) [action index per state] or None

    # action_values[s, a] = expected_rewards[s, a] + action_continuation[s, a] @ values
    # (S, A) + (S, A, S) @ (S,) -> (S, A)
    action_values = bellman_backup(expected_rewards, action_continuation, values)
    states = np.arange(action_values.shape[0])  # (S,) [state indices]
    actions = action_values.argmax(axis=1)  # (S,) [greedy action indices]
    # best_values[s] = action_values[states[s], actions[s]]
    best_values = action_values[states, actions]  # (S,)
    if previous_actions is not None:
        # still_greedy: (S,) bool [previous action reaches the maximum]
        still_greedy = action_values[states, previous_actions] == best_values
        actions = np.where(still_greedy, previous_actions, actions)
    return actions, best_values


def truncated_policy_iteration_history(
    model: tuple[NDArray, NDArray],
    j_truncate: int,
    *,
    initial_policy: ArrayLike | None = None,
    max_outer_iterations: int | None = None,
    residual_tolerance: float | None = None,
) -> tuple[NDArray, NDArray, NDArray]:
    """Run Math-RL Algorithm 4.3 starting with a given policy (uniform by default).

    History starts after j sweeps under the initial policy from an internal zero
    estimate. The outer budget counts subsequent rounds. Return outer values,
    final greedy actions, and one optimality residual per outer value.
    """
    if max_outer_iterations is None and residual_tolerance is None:
        residual_tolerance = _DEFAULT_RESIDUAL_TOLERANCE
    expected_rewards, action_continuation = model  # (S, A), (S, A, S)
    policy_0 = initial_policy_table(expected_rewards.shape, initial_policy)
    rewards, continuation = average_action_model(
        expected_rewards, action_continuation, policy_0
    )
    evaluation_start = np.zeros_like(rewards)
    remaining_sweeps = j_truncate
    outer_values, residuals = [], []
    # Preserve deterministic initial choices on ties. Other rows use the first maximizer.
    actions = np.where(policy_0.max(axis=1) == 1.0, policy_0.argmax(axis=1), 0)

    while True:
        values = policy_evaluation(
            rewards, continuation, evaluation_start, j_truncate=remaining_sweeps
        )
        actions, greedy_values = policy_improvement(
            expected_rewards, action_continuation, values, previous_actions=actions
        )
        residual = float(max_value_difference(greedy_values, values))
        outer_values.append(values)  # v_k after evaluating pi_k
        residuals.append(residual)  # ||T_* v_k - v_k||_inf
        if residual_tolerance is not None and residual <= residual_tolerance:
            break
        if (
            max_outer_iterations is not None
            and len(outer_values) - 1 >= max_outer_iterations
        ):
            break

        rewards, continuation = select_action_model(model, actions)
        # Improvement already computed the first backup under pi_{k+1}.
        evaluation_start = greedy_values
        remaining_sweeps = j_truncate - 1

    # K completed rounds -> (K + 1, S), (S,), (K + 1,)
    return np.asarray(outer_values), actions, np.asarray(residuals)
