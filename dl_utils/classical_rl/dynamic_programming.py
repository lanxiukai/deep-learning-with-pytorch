"""Synchronous policy evaluation and truncated policy iteration for finite MDPs."""

from itertools import count

import numpy as np
from numpy.typing import NDArray

from dl_utils.classical_rl.tabular import TabularMDP

_DEFAULT_RESIDUAL_TOLERANCE = 1e-12


def bellman_backup(rewards: NDArray, continuation: NDArray, values: NDArray) -> NDArray:
    """Use an old value vector to compute one set of expected return targets."""
    return rewards + continuation @ values


def policy_model(mdp: TabularMDP, policy: NDArray) -> tuple[NDArray, NDArray]:
    """Return expected rewards and terminal-masked transitions under a policy."""
    # S = mdp.num_states, A = mdp.num_actions
    # policy, mdp.expected_rewards: (S, A)
    # mdp.P: (S, A, S) [state, action, next state]
    # mdp.terminal: (S,) [next state]
    rewards = (policy * mdp.expected_rewards).sum(axis=1)  # (S,)
    # transition[s] = policy[s] @ mdp.P[s] for each current state s
    # (A,) @ (A, S) -> (S,) [S: next-state axis]
    transition = np.einsum("sa,san->sn", policy, mdp.P)  # (S, S) [state, next state]
    return rewards, transition * (~mdp.terminal)


def policy_evaluation(
    rewards: NDArray,
    continuation: NDArray,
    initial_values: NDArray,
    *,
    j_truncate: int = 1,
) -> list[NDArray]:
    """Perform j_truncate synchronous backups under a fixed policy.

    Rewards and initial values have shape (S,) and continuation has shape (S, S).
    Return the value history including the initial value.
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


def exact_policy_value(mdp: TabularMDP, policy: NDArray, gamma: float) -> NDArray:
    """Solve policy evaluation, masking all continuation into terminal states.

    gamma=1 is supported for proper episodic policies; singular continuing
    systems raise NumPy's LinAlgError instead of manufacturing a solution.
    """
    rewards, transition = policy_model(mdp, np.asarray(policy, dtype=float))
    # v = rewards + (gamma * transition) @ v
    # (I - gamma * transition) @ v = rewards, I = np.eye(S)
    # (S, S) @ (S,) -> (S,)
    return np.linalg.solve(np.eye(mdp.num_states) - gamma * transition, rewards)


def policy_improvement(
    action_rewards: NDArray,
    action_continuation: NDArray,
    values: NDArray,
    previous_actions: NDArray | None = None,
) -> tuple[NDArray, NDArray]:
    """Compute action lookahead values and return the greedy actions and values.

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
    """Start with v_0 = 0 and choose the first policy pi_1 greedily.

    Evaluate each policy for j_truncate synchronous sweeps, then improve it.
    A greedy lookahead supplies the first sweep of the following evaluation.
    Stop at the round limit or the optimality residual tolerance, which defaults
    to 1e-12 when both stopping parameters are omitted.

    Return the value history, the policy greedy with respect to the final value,
    and the final optimality residual. With record_every_sweep, include all sweeps.
    """
    if max_outer_iterations is None and residual_tolerance is None:
        residual_tolerance = _DEFAULT_RESIDUAL_TOLERANCE
    # S = mdp.num_states, A = mdp.num_actions
    # mdp.P: (S, A, S) [state, action, next state]
    # mdp.terminal: (S,) [next state]
    states = np.arange(mdp.num_states)  # (S,) [state indices]
    action_rewards = mdp.expected_rewards  # (S, A) [state, action]
    action_continuation = gamma * mdp.P * (~mdp.terminal)  # (S, A, S)

    values = np.zeros(mdp.num_states)  # (S,) [v_0]
    history = [values]  # v_0, then one (S,) vector per sweep
    # actions: (S,) [pi_1 action indices], first_sweep: (S,) [T_* v_0]
    actions, first_sweep = policy_improvement(
        action_rewards, action_continuation, values
    )

    for completed_rounds in count():
        # k = completed_rounds, first_sweep = T_* v_k = T_{pi_{k+1}} v_k
        residual = float(np.max(np.abs(first_sweep - values)))  # ||T_* v_k - v_k||_inf
        if (
            max_outer_iterations is not None
            and completed_rounds >= max_outer_iterations
        ) or (residual_tolerance is not None and residual <= residual_tolerance):
            break

        # (s, actions[s]) pairs, with the next-state axis in policy_continuation
        policy_rewards = action_rewards[states, actions]  # (S,)
        policy_continuation = action_continuation[states, actions]  # (S, S)
        # evaluation_history: first_sweep, then j_truncate - 1 new (S,) vectors
        evaluation_history = policy_evaluation(
            policy_rewards,
            policy_continuation,
            first_sweep,
            j_truncate=j_truncate - 1,
        )
        history.extend(evaluation_history)
        values = evaluation_history[-1]  # (S,) [v_{k+1}]

        # Improve from v_{k+1} to pi_{k+2} for the next evaluation.
        actions, first_sweep = policy_improvement(
            action_rewards, action_continuation, values, previous_actions=actions
        )

    policy = np.eye(mdp.num_actions)[actions]  # (S, A) [one-hot actions]
    # stride 1 for every sweep, j_truncate for outer-round snapshots
    stride = 1 if record_every_sweep else j_truncate
    return np.asarray(history[::stride]), policy, residual
