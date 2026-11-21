"""Synchronous policy evaluation and truncated policy iteration for finite MDPs."""

from collections.abc import Callable, Sequence

import numpy as np
from numpy.typing import NDArray

from dl_utils.classical_rl.tabular import TabularMDP

_DEFAULT_RESIDUAL_TOLERANCE = 1e-12


def bellman_backup(rewards: NDArray, continuation: NDArray, values: NDArray) -> NDArray:
    """Apply r + C @ v, where C already includes the discount and terminal mask."""
    return rewards + continuation @ values


def max_value_difference(values: NDArray, other_values: NDArray) -> np.number | NDArray:
    """Compute max_s |v(s) - w(s)| with the state axis last.

    A pair of (S,) vectors gives one scalar. A pair of (T, S) histories
    gives one maximum per value table, with shape (T,).
    """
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
) -> list[NDArray]:
    """Perform j_truncate synchronous backups under a fixed policy.

    The caller prepares r_pi (S,) and the discounted, masked continuation (S, S).
    Start at initial_values (S,) and include it in the returned history.
    """
    history = [initial_values]
    for _ in range(j_truncate):
        history.append(bellman_backup(rewards, continuation, history[-1]))
    return history


def evaluate_policy_to_convergence(
    rewards: NDArray,
    continuation: NDArray,
    initial_values: NDArray,
    *,
    residual_tolerance: float = _DEFAULT_RESIDUAL_TOLERANCE,
) -> tuple[list[NDArray], list[float], float]:
    """Repeat single-sweep policy evaluation until the residual meets the tolerance."""
    history, residuals = [initial_values], []
    while True:
        values = history[-1]
        updated = bellman_backup(rewards, continuation, values)
        residual = float(max_value_difference(updated, values))
        if residual <= residual_tolerance:
            return history, residuals, residual
        history.append(updated)
        residuals.append(residual)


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
    record_every_sweep: bool = False,
) -> tuple[NDArray, NDArray, float]:
    """Run Math-RL Algorithm 4.3 starting at v_0 = 0.

    Giving v_0 directly skips the evaluation of an initial pi_0. From each
    v_k, improve to a greedy pi_{k+1}, then hold that policy fixed for
    j_truncate sweeps starting at v_k. With one sweep this is value iteration.

    Return the outer values from v_0 onward, the one-hot policy greedy at
    the last value, and that value's optimality residual. Set record_every_sweep
    to include inner values. If both stopping parameters are omitted, stop
    when the optimality residual is at most 1e-12.
    """
    history, actions, residual = _run_truncated_policy_iteration(
        action_model(mdp, gamma),
        j_truncate,
        max_outer_iterations=max_outer_iterations,
        residual_tolerance=residual_tolerance,
        record_every_sweep=record_every_sweep,
    )
    return history, np.eye(mdp.num_actions)[actions], residual


def _run_truncated_policy_iteration(
    model: tuple[NDArray, NDArray],
    j_truncate: int,
    *,
    max_outer_iterations: int | None = None,
    residual_tolerance: float | None = None,
    record_every_sweep: bool = False,
) -> tuple[NDArray, NDArray, float]:
    """Return value snapshots, final greedy actions, and the optimality residual."""
    if j_truncate < 1:
        raise ValueError("j_truncate must be at least 1")
    if max_outer_iterations is None and residual_tolerance is None:
        residual_tolerance = _DEFAULT_RESIDUAL_TOLERANCE
    action_rewards, action_continuation = model
    history = [np.zeros(action_rewards.shape[0])]
    greedy_actions = None
    completed_rounds = 0

    while True:
        # Policy improvement at v_k, including v_0 and the final value.
        values = history[-1]
        greedy_actions, first_sweep = policy_improvement(
            action_rewards, action_continuation, values, previous_actions=greedy_actions
        )
        residual = float(max_value_difference(first_sweep, values))
        if residual_tolerance is not None and residual <= residual_tolerance:
            break
        if (
            max_outer_iterations is not None
            and completed_rounds >= max_outer_iterations
        ):
            break

        # Evaluate pi_{k+1} from v_k. Sweep 1 is already T_* v_k = T_{pi_{k+1}} v_k.
        sweeps = [first_sweep]
        if j_truncate > 1:
            rewards, continuation = _model_for_actions(model, greedy_actions)
            sweeps = policy_evaluation(
                rewards, continuation, first_sweep, j_truncate=j_truncate - 1
            )
        if record_every_sweep:
            history.extend(sweeps)
        else:
            history.append(sweeps[-1])
        completed_rounds += 1

    return np.asarray(history), greedy_actions, residual


def optimality_residual_history(
    action_rewards: NDArray, action_continuation: NDArray, value_history: NDArray
) -> NDArray:
    """Compute ||T_* v - v||_inf for each row of value_history (T, S)."""
    # Back up all T value tables as columns of (S, T).
    action_values = bellman_backup(
        action_rewards[..., None], action_continuation, value_history.T
    )  # (S, A, T)
    greedy_values = action_values.max(axis=1).T  # (T, S)
    return np.asarray(max_value_difference(greedy_values, value_history))


def tpi_backup_counts(
    mdp: TabularMDP, j_truncate: int, outer_iterations: int
) -> tuple[NDArray, int]:
    """Count logical backups at nonterminal states for truncated policy iteration.

    Return cumulative state backups at outer boundaries starting at v_0,
    and the total number of state-action backups including the final lookahead.
    """
    nonterminal_count = mdp.num_nonterminal_states
    completed_rounds = np.arange(outer_iterations + 1)
    state_backups = completed_rounds * j_truncate * nonterminal_count
    # The lookahead at v_0 and each later boundary evaluates every action.
    greedy_lookaheads = outer_iterations + 1
    # The lookahead supplies sweep 1. Each remaining sweep uses one action per state.
    fixed_policy_sweeps = outer_iterations * (j_truncate - 1)
    state_action_backups = nonterminal_count * (
        greedy_lookaheads * mdp.num_actions + fixed_policy_sweeps
    )
    return state_backups, state_action_backups


def compare_policy_evaluation(
    policy: NDArray,
    rewards: NDArray,
    masked_transition: NDArray,
    *,
    gamma: float,
    nonterminal_count: int,
) -> tuple[dict[str, NDArray], dict[str, int | float]]:
    """Compare iterative and linear solutions of the same fixed-policy equation."""
    continuation = gamma * masked_transition
    exact = solve_policy_value(rewards, continuation)
    history, residuals, final_residual = evaluate_policy_to_convergence(
        rewards, continuation, np.zeros_like(rewards)
    )
    arrays = {
        "policy": policy,
        "exact": exact,
        "history": np.asarray(history),
        "residuals": np.asarray(residuals),
    }
    summary = {
        "sweeps": len(residuals),
        "logical_state_backups": len(residuals) * nonterminal_count,
        "linear_solves": 1,
        "final_bellman_residual": final_residual,
        "max_value_error": float(max_value_difference(history[-1], exact)),
        "residual_error_bound": final_residual / (1 - gamma),
    }
    return arrays, summary


def compare_truncations(
    mdp: TabularMDP,
    gamma: float,
    j_truncate_values: Sequence[int],
    *,
    max_outer_iterations: int | None = None,
    residual_tolerance: float | None = None,
    on_stage_start: Callable[[float, int], None] | None = None,
    on_stage_complete: Callable[[int], object] | None = None,
) -> tuple[
    dict[str, NDArray],
    dict[str, dict[str, int | float | None]],
    dict[int, tuple[NDArray, NDArray]],
]:
    """Compare truncation lengths using value iteration to find a reference policy.

    For each setting, report (gamma, j_truncate) at the start and one
    completed stage at the end when the callbacks are supplied.
    """
    model = action_model(mdp, gamma)
    _, reference_actions, _ = _run_truncated_policy_iteration(model, j_truncate=1)
    reference_values = solve_policy_value(*_model_for_actions(model, reference_actions))
    arrays, summary, curves = {"reference": reference_values}, {}, {}
    for j_truncate in j_truncate_values:
        if on_stage_start is not None:
            on_stage_start(gamma, j_truncate)
        sweep_history, actions, optimality_residual = _run_truncated_policy_iteration(
            model,
            j_truncate,
            max_outer_iterations=max_outer_iterations,
            residual_tolerance=residual_tolerance,
            record_every_sweep=True,
        )
        # One outer round completes j_truncate sweeps. Index 0 is the initial table.
        outer_history = sweep_history[::j_truncate]
        completed_rounds = np.arange(len(outer_history))
        outer_iterations = len(outer_history) - 1
        backup_counts, action_backups = tpi_backup_counts(
            mdp, j_truncate, outer_iterations
        )
        policy_value = solve_policy_value(*_model_for_actions(model, actions))
        residual_history = optimality_residual_history(*model, sweep_history)
        curves[j_truncate] = (completed_rounds, residual_history[::j_truncate])
        method = f"j_{j_truncate}"
        summary[method] = {
            "j_truncate": j_truncate,
            "outer_iterations": outer_iterations,
            "logical_state_backups": int(backup_counts[-1]),
            "logical_state_action_backups": action_backups,
            "bellman_residual": optimality_residual,
            "residual_tolerance": residual_tolerance,
            "max_value_error": float(
                max_value_difference(outer_history[-1], reference_values)
            ),
            "extracted_policy_error": float(
                max_value_difference(policy_value, reference_values)
            ),
        }
        arrays[f"{method}_values"] = outer_history
        arrays[f"{method}_policy"] = np.eye(mdp.num_actions)[actions]
        arrays[f"{method}_policy_value"] = policy_value
        arrays[f"{method}_backups"] = backup_counts
        arrays[f"{method}_bellman_residuals"] = residual_history
        if on_stage_complete is not None:
            on_stage_complete(1)

    return arrays, summary, curves
