"""Tabular temporal-difference prediction and control."""

import numpy as np
from numpy.typing import ArrayLike, NDArray

from dl_utils.classical_rl.rl_math import (
    discounted_returns,
    epsilon_greedy_probabilities,
)
from dl_utils.classical_rl.sampling import sample_epsilon_greedy_action


def lambda_returns(
    rewards: ArrayLike,
    trajectory_values: ArrayLike,
    gamma: float,
    trace_decay: float,
    *,
    terminated: bool,
) -> NDArray:
    """Frozen-value forward lambda targets for one episode or capped fragment.

    trajectory_values contains V(S_0)..V(S_T) from the same frozen table.
    A terminal boundary is zero. A cutoff retains V(S_T).
    """
    reward_array = np.asarray(rewards, dtype=float)  # (T,) [R_{t+1} per step]
    values = np.asarray(trajectory_values, dtype=float)  # (T + 1,) [frozen V(S_t)]
    targets = np.empty(len(reward_array))
    # terminated () bool [whether S_T is terminal, even at the step cap]
    tail = 0.0 if terminated else values[-1]  # () [initial G_T^lambda]
    for t in reversed(range(len(reward_array))):  # t = T - 1, ..., 0
        # next_value () [V(S_{t+1}), zero on the terminal transition]
        next_value = 0.0 if terminated and t == len(reward_array) - 1 else values[t + 1]
        # trace_decay = lambda, tail () [G_{t+1}^lambda -> G_t^lambda]
        tail = reward_array[t] + gamma * (
            (1 - trace_decay) * next_value + trace_decay * tail
        )
        targets[t] = tail
    return targets  # (T,) [G_0^lambda, ..., G_{T-1}^lambda]


def _update_values(values, states, targets, alpha, *, start=0):
    # values (S,) [V(s), updated in place], states[t] = S_t
    # targets (K,) [target j for states[start + j]]
    for t, target in enumerate(targets, start=start):
        state = states[t]
        values[state] += alpha * (target - values[state])


def update_n_step_td(
    values,
    states,
    rewards,
    *,
    n,
    alpha,
    gamma,
    terminated,
    truncated,
):
    """Update the oldest ready n-step window and flush pending starts at a boundary."""
    # values (S,) [V(s)], states (L + 1,) [S_0, ..., S_L]
    # rewards (L,) [R_1, ..., R_L, one reward per transition]
    length = len(rewards)  # L transitions collected so far in this fragment
    # terminated [terminal state], truncated [nonterminal cutoff]
    at_end = terminated or truncated
    if length < n and not at_end:
        return  # wait for a full n-step window
    first = max(0, length - n)  # time index of the oldest pending start
    # tail () [shared pre-update V(S_L), zero at true termination]
    tail = 0.0 if terminated else values[states[-1]]
    # rewards[first:] [last n rewards in time order, or all L if L < n]
    # targets (L - first,) [suffix returns for times first, ..., L - 1]
    targets = discounted_returns(rewards[first:], gamma, tail_value=tail)
    # Keep every pending target at the boundary, including shorter windows.
    if not at_end:
        targets = targets[:1]  # (1,) [newly completed n-step window]
    _update_values(values, states, targets, alpha, start=first)


def update_forward_lambda(
    values,
    states,
    rewards,
    *,
    alpha,
    gamma,
    trace_decay,
    terminated,
):
    """Fit every visit to its lambda-return using one frozen value snapshot."""
    # values (S,) [V(s)], states (T + 1,) [S_0, ..., S_T]
    # rewards (T,) [R_1, ..., R_T]
    targets = lambda_returns(
        rewards,
        values[np.asarray(states, dtype=int)],  # (T + 1,) [pre-update V(S_t)]
        gamma,
        trace_decay,
        terminated=terminated,
    )
    # targets (T,) [G_t^lambda for states[t]]. Update values in place from t = 0.
    _update_values(values, states, targets, alpha)


def update_td_lambda(
    values, transition, *, eligibility=None, alpha, gamma, trace_decay
):
    """Update V in place and return the accumulating trace for the next transition.

    Start each fragment with eligibility=None. Reuse the trace within the
    fragment and keep the learned values across resets.
    """
    # values (S,) [V(s)], eligibility (S,) [e_{t-1}(s)] when supplied
    if eligibility is None:
        eligibility = np.zeros_like(values)  # (S,) [e_{-1}(s) = 0]
    # transition [four scalars (S_t, R_{t+1}, S_{t+1}, terminal flag)]
    state, reward, next_state, terminated = transition
    # Use the pre-update V(S_{t+1}) on nonterminal transitions, including cutoffs.
    target = reward if terminated else reward + gamma * values[next_state]  # ()
    delta = target - values[state]  # () [one-step TD error delta_t]
    # e_t(s) = gamma * lambda * e_{t-1}(s) + 1[s == S_t], lambda = trace_decay
    eligibility *= gamma * trace_decay
    eligibility[state] += 1.0
    values += alpha * delta * eligibility  # (S,) [credit all traced states]
    return eligibility  # (S,) [e_t(s) for the next transition]


# For nonterminal next states. At termination the caller sets target = reward.
# reward () [R_{t+1}], gamma () [discount factor]
def sarsa_target(reward, gamma, next_values, next_action):
    """Bootstrap from the next action sampled by the behavior policy."""
    # next_values (A,) [Q(S_{t+1}, :)]
    # next_action int [sampled action index A_{t+1}]
    return reward + gamma * next_values[next_action]  # () [scalar TD target]


def expected_sarsa_target(reward, gamma, next_values, epsilon):
    """Average next-state action values under the epsilon-greedy policy."""
    # next_values (A,) [Q(S_{t+1}, :)]
    probabilities = epsilon_greedy_probabilities(next_values, epsilon)  # (A,)
    # (A,) @ (A,) -> (), sum_a [pi_epsilon(a | S_{t+1}) * Q(S_{t+1}, a)]
    return reward + gamma * (probabilities @ next_values)  # () [scalar TD target]


def q_learning_target(reward, gamma, next_values):
    """Bootstrap from the largest action value in the next state."""
    # next_values (A,) [Q(S_{t+1}, :)]
    return reward + gamma * next_values.max()  # () [scalar TD target]


def train_control_episode(
    mdp,
    q,
    action_rng,
    transition_rng,
    *,
    method,
    alpha,
    epsilon,
    gamma,
    max_episode_steps,
):
    """Update Q online and return the sum of observed rewards."""
    # q (S, A) [state-action values, updated in place]
    state, action = mdp.start_state, None  # S_0, first action yet to sample
    score = 0.0
    for _ in range(max_episode_steps):
        if action is None:
            # q[state] (A,) [Q(S_t, :)], draw one action index A_t
            action = sample_epsilon_greedy_action(q[state], epsilon, action_rng)
        pair = (state, action)  # (S_t, A_t) [indices into q]
        # One transition returns three scalars (S_{t+1}, R_{t+1}, terminal flag).
        next_state, reward, terminated = mdp.sample(*pair, transition_rng)
        next_action = None
        # Nonterminal targets use q[next_state] (A,), even at the step cap.
        if terminated:
            target = reward
        elif method == "sarsa":
            next_action = sample_epsilon_greedy_action(
                q[next_state], epsilon, action_rng
            )
            target = sarsa_target(reward, gamma, q[next_state], next_action)
        elif method == "expected_sarsa":
            target = expected_sarsa_target(reward, gamma, q[next_state], epsilon)
        else:  # Q-learning
            target = q_learning_target(reward, gamma, q[next_state])
        delta = target - q[pair]  # () [TD error]
        q[pair] += alpha * delta
        score += reward
        # Reuse Sarsa's sampled A_{t+1}. None triggers a new draw on the next step.
        state, action = next_state, next_action
        if terminated:
            break
    return score  # () [undiscounted sum of observed rewards]
