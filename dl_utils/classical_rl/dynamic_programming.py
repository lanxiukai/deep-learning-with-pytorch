"""Synchronous policy evaluation and truncated policy iteration for finite MDPs."""

from itertools import count

import numpy as np
from numpy.typing import NDArray

from dl_utils.classical_rl.tabular import TabularMDP

_DEFAULT_RESIDUAL_TOLERANCE = 1e-12


def bellman_backup(rewards: NDArray, continuation: NDArray, values: NDArray) -> NDArray:
    """Apply r + C @ v with a discounted, terminal-masked continuation C."""
    return rewards + continuation @ values


def action_model(mdp: TabularMDP, gamma: float) -> tuple[NDArray, NDArray]:
    """Prepare rewards (S, A) and continuation (S, A, S) for action lookahead.

    Continuation is gamma * P with the terminal successor entries set to zero.
    """
    action_continuation = gamma * mdp.P * (~mdp.terminal)
    return mdp.expected_rewards, action_continuation


def policy_model(mdp: TabularMDP, policy: NDArray) -> tuple[NDArray, NDArray]:
    """Average the model over policy (S, A) to get r_pi (S,) and masked P_pi (S, S).

    Zero the columns for terminal successors before applying a discount.
    """
    # S = mdp.num_states, A = mdp.num_actions
    # policy, mdp.expected_rewards: (S, A)
    # mdp.P: (S, A, S) [state, action, next state]
    # mdp.terminal: (S,) [next state]
    policy_rewards = (policy * mdp.expected_rewards).sum(axis=1)  # (S,)
    # transition[s] = policy[s] @ mdp.P[s] for each current state s
    # (A,) @ (A, S) -> (S,) [S: next-state axis]
    transition = np.einsum("sa,san->sn", policy, mdp.P)  # (S, S) [state, next state]
    masked_transition = transition * (~mdp.terminal)
    return policy_rewards, masked_transition


def policy_evaluation(
    rewards: NDArray,
    continuation: NDArray,
    initial_values: NDArray,
    *,
    j_truncate: int = 1,
) -> list[NDArray]:
    """Perform j_truncate synchronous backups under a fixed policy.

    The caller prepares r_pi (S,) and the discounted, masked continuation (S, S).
    Start at initial_values (S,) and include it in the returned history.
    """
    # rewards, initial_values: (S,) [state]
    # continuation: (S, S) [state, next state]
    values = initial_values
    history = [values]  # v_0, then one (S,) vector per sweep
    for _ in range(j_truncate):
        # (S,) + (S, S) @ (S,) -> (S,)
        values = bellman_backup(rewards, continuation, values)
        history.append(values)

    return history


def evaluate_policy_to_convergence(
    rewards: NDArray,
    continuation: NDArray,
    initial_values: NDArray,
    *,
    residual_tolerance: float = _DEFAULT_RESIDUAL_TOLERANCE,
) -> tuple[list[NDArray], list[float], float]:
    """Repeat single-sweep policy evaluation until the residual meets the tolerance."""
    # rewards, initial_values: (S,) [state]
    # continuation: (S, S) [state, next state]
    history, residuals = [initial_values], []
    while True:
        values = history[-1]  # (S,) [v]
        # Single-sweep history [v, T_pi v]
        updated = policy_evaluation(rewards, continuation, values)[-1]  # (S,)
        residual = float(np.max(np.abs(updated - values)))  # ||T_pi v - v||_inf
        if residual <= residual_tolerance:
            return history, residuals, residual  # final residual at history[-1]
        history.append(updated)
        residuals.append(residual)  # one scalar per saved sweep


def solve_policy_value(rewards: NDArray, continuation: NDArray) -> NDArray:
    """Solve the fixed-policy Bellman system for rewards (S,) and continuation (S, S)."""
    # v = rewards + continuation @ v
    # (I - continuation) @ v = rewards, I = np.eye(S)
    # (S, S) @ (S,) -> (S,)
    return np.linalg.solve(np.eye(rewards.shape[0]) - continuation, rewards)


def exact_policy_value(mdp: TabularMDP, policy: NDArray, gamma: float) -> NDArray:
    """Solve policy evaluation, masking all continuation into terminal states.

    gamma=1 is supported for proper episodic policies; singular continuing
    systems raise NumPy's LinAlgError instead of manufacturing a solution.
    """
    rewards, masked_transition = policy_model(mdp, np.asarray(policy, dtype=float))
    return solve_policy_value(rewards, gamma * masked_transition)


def policy_improvement(
    action_rewards: NDArray,
    action_continuation: NDArray,
    values: NDArray,
    previous_actions: NDArray | None = None,
) -> tuple[NDArray, NDArray]:
    """Compute Q from v and return argmax_a Q(s, a) and max_a Q(s, a).

    Prefer previous actions on ties.
    """
    # action_rewards: (S, A) [state, action]
    # action_continuation: (S, A, S) [state, action, next state]
    # values: (S,) [next state]
    # previous_actions: (S,) [action index per state] or None

    # action_values[s, a] = action_rewards[s, a] + action_continuation[s, a] @ values
    # (S, A) + (S, A, S) @ (S,) -> (S, A) [state, action]
    action_values = bellman_backup(action_rewards, action_continuation, values)
    states = np.arange(action_values.shape[0])  # (S,) [state indices]
    actions = action_values.argmax(axis=1)  # (S,) [greedy action indices]
    # best_values[s] = action_values[s, actions[s]]
    best_values = action_values[states, actions]  # (S,)
    if previous_actions is not None:
        actions = np.where(
            action_values[states, previous_actions] == best_values,  # (S,) [bool]
            previous_actions,
            actions,
        )
    return actions, best_values


def truncated_policy_iteration(
    mdp: TabularMDP,
    j_truncate: int,
    gamma: float,
    *,
    max_outer_iterations: int | None = None,
    residual_tolerance: float | None = None,
    record_every_sweep: bool = False,
) -> tuple[NDArray, NDArray, float]:
    """Alternate truncated policy evaluation and greedy improvement.

    Start with v_0 = 0 and choose pi_1 greedily. Each outer round uses the
    previous value to evaluate its current policy for j_truncate sweeps, then
    chooses the next policy. The greedy lookahead supplies the first sweep of
    that policy's evaluation. One sweep per round gives value iteration.

    Stop at the round limit or when the optimality residual meets the tolerance.
    The tolerance defaults to 1e-12 when both stopping parameters are omitted.
    Return the history starting at v_0, the final greedy policy, and the final
    residual. With record_every_sweep, the history includes inner sweeps.
    """
    if max_outer_iterations is None and residual_tolerance is None:
        residual_tolerance = _DEFAULT_RESIDUAL_TOLERANCE
    action_rewards, action_continuation = action_model(mdp, gamma)
    states = np.arange(mdp.num_states)  # (S,)

    values = np.zeros(mdp.num_states)  # (S,) [v_0]
    history = [values]  # v_0, then one (S,) vector per sweep
    # Select pi_1 from v_0 and save its first evaluation sweep T_* v_0.
    greedy_actions, first_sweep = policy_improvement(
        action_rewards, action_continuation, values
    )
    remaining_sweeps = j_truncate - 1

    for completed_rounds in count():
        # k = completed_rounds, first_sweep = T_* v_k = T_{pi_{k+1}} v_k
        optimality_residual = float(np.max(np.abs(first_sweep - values)))
        reached_round_limit = (
            max_outer_iterations is not None
            and completed_rounds >= max_outer_iterations
        )
        converged = (
            residual_tolerance is not None and optimality_residual <= residual_tolerance
        )
        if reached_round_limit or converged:
            break

        # Select the model for (s, greedy_actions[s]) to evaluate pi_{k+1}.
        policy_rewards = action_rewards[states, greedy_actions]  # (S,)
        policy_continuation = action_continuation[states, greedy_actions]  # (S, S)
        # The lookahead gave sweep 1 from v_k. Apply the remaining sweeps to it.
        evaluation_history = policy_evaluation(
            policy_rewards,
            policy_continuation,
            first_sweep,
            j_truncate=remaining_sweeps,
        )
        history.extend(evaluation_history)
        values = evaluation_history[-1]  # (S,) [v_{k+1}]

        # Improve from v_{k+1} to pi_{k+2} for the next evaluation.
        greedy_actions, first_sweep = policy_improvement(
            action_rewards, action_continuation, values, previous_actions=greedy_actions
        )

    policy = np.eye(mdp.num_actions)[greedy_actions]  # (S, A) [one-hot actions]
    # stride 1 for every sweep, j_truncate for outer-round snapshots
    stride = 1 if record_every_sweep else j_truncate
    return np.asarray(history[::stride]), policy, optimality_residual
