"""Synchronous policy evaluation and truncated policy iteration for finite MDPs."""

import numpy as np
from numpy.typing import NDArray

from dl_utils.classical_rl.tabular import TabularMDP

_DEFAULT_RESIDUAL_TOLERANCE = 1e-12


def bellman_backup(rewards: NDArray, continuation: NDArray, values: NDArray) -> NDArray:
    """Apply r + C @ v, where C already includes the discount and terminal mask."""
    return rewards + continuation @ values


def max_value_difference(values: NDArray, other_values: NDArray) -> np.number | NDArray:
    """Compute max_s |v(s) - w(s)| with the state axis last."""
    return np.max(np.abs(values - other_values), axis=-1)


def policy_model(mdp: TabularMDP, policy: NDArray) -> tuple[NDArray, NDArray]:
    """Average over actions to get r_pi (S,) and terminal-masked P_pi (S, S).

    For current state s and successor n, P_pi[s,n] = sum_a pi[s,a] P[s,a,n].
    """
    policy_rewards = (policy * mdp.expected_rewards).sum(axis=1)
    transition = np.einsum("sa,san->sn", policy, mdp.P)
    return policy_rewards, mdp.mask_terminal_successors(transition)


def policy_evaluation(
    rewards: NDArray,
    continuation: NDArray,
    initial_values: NDArray,
    *,
    j_truncate: int = 1,
) -> NDArray:
    """Return the value after j_truncate synchronous backups under a fixed policy."""
    values = initial_values
    for _ in range(j_truncate):
        values = bellman_backup(rewards, continuation, values)
    return values


def solve_policy_value(rewards: NDArray, continuation: NDArray) -> NDArray:
    """Solve (I - gamma P_pi) v_pi = r_pi for the fixed policy."""
    return np.linalg.solve(np.eye(rewards.shape[0]) - continuation, rewards)


def exact_policy_value(mdp: TabularMDP, policy: NDArray, gamma: float) -> NDArray:
    """Solve for v_pi, including proper episodic policies with gamma=1.

    A singular Bellman system raises NumPy's LinAlgError.
    """
    rewards, masked_transition = policy_model(mdp, np.asarray(policy, dtype=float))
    return solve_policy_value(rewards, gamma * masked_transition)


def action_model(mdp: TabularMDP, gamma: float) -> tuple[NDArray, NDArray]:
    """Prepare rewards (S, A) and discounted, masked transitions (S, A, S)."""
    return mdp.expected_rewards, gamma * mdp.mask_terminal_successors(mdp.P)


def _model_for_actions(
    model: tuple[NDArray, NDArray], actions: NDArray
) -> tuple[NDArray, NDArray]:
    """Select r_pi (S,) and gamma P_pi (S, S) for a deterministic policy."""
    rewards, continuation = model
    states = np.arange(len(actions))
    return rewards[states, actions], continuation[states, actions]


def exact_value_for_actions(
    model: tuple[NDArray, NDArray], actions: NDArray
) -> NDArray:
    """Solve the Bellman equation for the action chosen in each state."""
    return solve_policy_value(*_model_for_actions(model, actions))


def policy_improvement(
    action_rewards: NDArray,
    action_continuation: NDArray,
    values: NDArray,
    previous_actions: NDArray | None = None,
) -> tuple[NDArray, NDArray]:
    """Form Q (S, A) from values (S,), then return greedy actions and their values.

    Keep the previous action at any state where it still attains the maximum.
    """
    # Q(s,a) = r(s,a) + gamma * sum_n P(n|s,a) v(n), over nonterminal successors n.
    action_values = bellman_backup(action_rewards, action_continuation, values)
    states = np.arange(action_values.shape[0])
    actions = action_values.argmax(axis=1)
    best_values = action_values[states, actions]
    if previous_actions is not None:
        still_greedy = action_values[states, previous_actions] == best_values
        actions = np.where(still_greedy, previous_actions, actions)
    return actions, best_values


def truncated_policy_iteration(
    mdp: TabularMDP,
    j_truncate: int,
    gamma: float,
    *,
    max_outer_iterations: int | None = None,
    residual_tolerance: float | None = None,
) -> tuple[NDArray, NDArray, float]:
    """Run Math-RL Algorithm 4.3 starting at v_0 = 0.

    Giving v_0 directly skips the evaluation of an initial pi_0. From each
    v_k, improve to a greedy pi_{k+1}, then hold that policy fixed for
    j_truncate sweeps starting at v_k. With one sweep this is value iteration.

    Return the outer values from v_0 onward, the one-hot policy greedy at
    the last value, and that value's optimality residual. If both stopping
    parameters are omitted, stop when the optimality residual is at most 1e-12.
    """
    history, actions, residuals = truncated_policy_iteration_history(
        action_model(mdp, gamma),
        j_truncate,
        max_outer_iterations=max_outer_iterations,
        residual_tolerance=residual_tolerance,
    )
    return history, np.eye(mdp.num_actions)[actions], float(residuals[-1])


def truncated_policy_iteration_history(
    model: tuple[NDArray, NDArray],
    j_truncate: int,
    *,
    max_outer_iterations: int | None = None,
    residual_tolerance: float | None = None,
) -> tuple[NDArray, NDArray, NDArray]:
    """Return outer values, final greedy actions, and residuals for an action model."""
    if j_truncate < 1:
        raise ValueError("j_truncate must be at least 1")
    if max_outer_iterations is None and residual_tolerance is None:
        residual_tolerance = _DEFAULT_RESIDUAL_TOLERANCE
    action_rewards, action_continuation = model
    outer_values = [np.zeros(action_rewards.shape[0])]
    residuals = []
    greedy_actions = None

    while True:
        # Policy improvement at v_k, including v_0 and the final value.
        values = outer_values[-1]
        greedy_actions, first_sweep = policy_improvement(
            action_rewards, action_continuation, values, previous_actions=greedy_actions
        )
        residual = float(max_value_difference(first_sweep, values))
        residuals.append(residual)
        if residual_tolerance is not None and residual <= residual_tolerance:
            break
        if (
            max_outer_iterations is not None
            and len(outer_values) - 1 >= max_outer_iterations
        ):
            break

        # Evaluate pi_{k+1} from v_k. Sweep 1 is already T_* v_k = T_{pi_{k+1}} v_k.
        next_values = first_sweep
        if j_truncate > 1:
            rewards, continuation = _model_for_actions(model, greedy_actions)
            next_values = policy_evaluation(
                rewards, continuation, first_sweep, j_truncate=j_truncate - 1
            )
        outer_values.append(next_values)

    return np.asarray(outer_values), greedy_actions, np.asarray(residuals)


def tpi_backup_counts(
    mdp: TabularMDP, j_truncate: int, outer_iterations: int
) -> tuple[NDArray, int]:
    """Return cumulative state backups and total state-action backups at nonterminals."""
    states = mdp.num_nonterminal_states
    state_backups = np.arange(outer_iterations + 1) * j_truncate * states
    # Each boundary uses all actions. Each inner sweep after the first uses one.
    greedy_action_backups = (outer_iterations + 1) * mdp.num_actions
    fixed_policy_sweeps = outer_iterations * (j_truncate - 1)
    return state_backups, states * (greedy_action_backups + fixed_policy_sweeps)
