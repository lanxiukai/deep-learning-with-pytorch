"""Synchronous policy evaluation and truncated policy iteration for finite MDPs."""

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

from dl_utils.classical_rl.tabular import TabularMDP, initial_policy_table

_DEFAULT_RESIDUAL_TOLERANCE = 1e-12


def bellman_backup(rewards: NDArray, continuation: NDArray, values: NDArray) -> NDArray:
    """Apply r + C @ v, where C already includes the discount and terminal mask."""
    return rewards + continuation @ values


def max_value_difference(values: NDArray, other_values: NDArray) -> np.number | NDArray:
    """Compute max_s |v(s) - w(s)| with the state axis last."""
    # Broadcasted difference (..., S) -> (...), scalar for (S,)
    return np.max(np.abs(values - other_values), axis=-1)


def _model_for_policy(
    rewards: NDArray, transitions: NDArray, policy: NDArray
) -> tuple[NDArray, NDArray]:
    """Average the action axis of both model tables under the given policy."""
    return (policy * rewards).sum(axis=1), np.einsum("sa,san->sn", policy, transitions)


def policy_model(mdp: TabularMDP, policy: NDArray) -> tuple[NDArray, NDArray]:
    """Return policy rewards and terminal-masked transitions."""
    rewards, transitions = _model_for_policy(mdp.expected_rewards, mdp.P, policy)
    return rewards, mdp.mask_terminal_successors(transitions)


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


def action_model(mdp: TabularMDP, gamma: float) -> tuple[NDArray, NDArray]:
    """Prepare rewards (S, A) and discounted, masked transitions (S, A, S)."""
    return mdp.expected_rewards, gamma * mdp.mask_terminal_successors(mdp.P)


def _model_for_actions(
    model: tuple[NDArray, NDArray], actions: NDArray
) -> tuple[NDArray, NDArray]:
    """Select the model for the given action indices."""
    # actions: (S,) [action index per state]
    rewards, continuation = model  # (S, A), (S, A, S)
    states = np.arange(len(actions))  # (S,) [state indices]
    # (s, actions[s]) pairs -> rewards (S,), continuation (S, S)
    return rewards[states, actions], continuation[states, actions]


def policy_improvement(
    action_rewards: NDArray,
    action_continuation: NDArray,
    values: NDArray,
    previous_actions: NDArray | None = None,
) -> tuple[NDArray, NDArray]:
    """Return greedy actions and values, preserving previous maximizers."""
    # action_rewards: (S, A) [state, action]
    # action_continuation: (S, A, S) [state, action, next state]
    # values: (S,) [next state]
    # previous_actions: (S,) [action index per state] or None

    # action_values[s, a] = action_rewards[s, a] + action_continuation[s, a] @ values
    # (S, A) + (S, A, S) @ (S,) -> (S, A)
    action_values = bellman_backup(action_rewards, action_continuation, values)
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
    action_rewards, action_continuation = model  # (S, A), (S, A, S)
    policy = initial_policy_table(action_rewards.shape, initial_policy)
    rewards, continuation = _model_for_policy(
        action_rewards, action_continuation, policy
    )
    # The first sweep under pi_0 gives T_pi_0(0) = r_pi_0.
    first_values = policy_evaluation(
        rewards, continuation, rewards, j_truncate=j_truncate - 1
    )
    outer_values = [first_values]
    residuals = []  # one scalar per outer value
    # Preserve deterministic initial choices on ties. Other rows use the first maximizer.
    greedy_actions = np.where(policy.max(axis=1) == 1.0, policy.argmax(axis=1), 0)

    while True:
        # k = len(outer_values) - 1, including the final boundary
        values = outer_values[-1]  # (S,) [v_k]
        # greedy_actions: (S,) [pi_{k+1}], greedy_values: (S,) [T_* v_k]
        greedy_actions, greedy_values = policy_improvement(
            action_rewards, action_continuation, values, previous_actions=greedy_actions
        )
        residual = float(max_value_difference(greedy_values, values))
        residuals.append(residual)  # ||T_* v_k - v_k||_inf
        if residual_tolerance is not None and residual <= residual_tolerance:
            break
        if (
            max_outer_iterations is not None
            and len(outer_values) - 1 >= max_outer_iterations
        ):
            break

        # greedy_values = T_* v_k = T_{pi_{k+1}} v_k (first sweep)
        next_values = greedy_values
        if j_truncate > 1:
            # Remaining j_truncate - 1 sweeps under pi_{k+1}
            # One-hot pi(a | s) = 1[a == greedy_actions[s]] -> action indexing
            rewards, continuation = _model_for_actions(model, greedy_actions)
            next_values = policy_evaluation(
                rewards, continuation, greedy_values, j_truncate=j_truncate - 1
            )
        outer_values.append(next_values)  # (S,) [v_{k+1}]

    # K completed rounds -> (K + 1, S), (S,), (K + 1,)
    return np.asarray(outer_values), greedy_actions, np.asarray(residuals)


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
