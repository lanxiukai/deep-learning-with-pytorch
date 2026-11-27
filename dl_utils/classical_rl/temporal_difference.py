"""Tabular temporal-difference prediction and control."""

import numpy as np
from numpy.typing import ArrayLike, NDArray

from dl_utils.classical_rl.rl_math import (
    discounted_returns,
    epsilon_greedy_probabilities,
)
from dl_utils.classical_rl.sampling import sample_epsilon_greedy_action

CONTROL_METHODS = ("sarsa", "expected_sarsa", "q_learning")


def lambda_returns(
    rewards: ArrayLike,
    trajectory_values: ArrayLike,
    gamma: float,
    trace_decay: float,
    *,
    terminated: bool,
) -> NDArray:
    """Frozen-value forward lambda targets for one episode or capped fragment.

    trajectory_values contains V(S_0)..V(S_L) from the same frozen table.
    A terminal boundary is zero; a cutoff retains V(S_L). Compute all targets
    before updating values when testing the offline forward/backward identity.
    """
    reward_array = np.asarray(rewards, dtype=float)
    values = np.asarray(trajectory_values, dtype=float)
    targets = np.empty(len(reward_array))
    tail = 0.0 if terminated else values[-1]
    for index in range(len(reward_array) - 1, -1, -1):
        next_value = (
            0.0 if terminated and index == len(reward_array) - 1 else values[index + 1]
        )
        tail = reward_array[index] + gamma * (
            (1 - trace_decay) * next_value + trace_decay * tail
        )
        targets[index] = tail
    return targets


def td_error(values, state, reward, successor, terminated, gamma):
    """Compute the one-step prediction error from the pre-update value table."""
    target = reward if terminated else reward + gamma * values[successor]
    return target - values[state]


def td_lambda_step(values, eligibility, transition, *, alpha, gamma, trace_decay):
    """Apply one online TD(lambda) update and return the pre-update TD error."""
    state, reward, successor, terminated = transition
    delta = td_error(values, state, reward, successor, terminated, gamma)
    eligibility *= gamma * trace_decay
    eligibility[state] += 1.0
    values += alpha * delta * eligibility
    return delta


def _update_values(values, visits, states, targets, alpha, *, start=0):
    for t, target in enumerate(targets, start=start):
        state = states[t]
        values[state] += alpha * (target - values[state])
        visits[state] += 1


def update_n_step_td(
    values,
    visits,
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
    length = len(rewards)
    at_end = terminated or truncated
    if length < n and not at_end:
        return
    first = max(0, length - n)
    tail = 0.0 if terminated else values[states[-1]]
    targets = discounted_returns(rewards[first:], gamma, tail_value=tail)
    # All remaining starts at a boundary share the pre-update endpoint value.
    if not at_end:
        targets = targets[:1]
    _update_values(values, visits, states, targets, alpha, start=first)


def update_forward_lambda(
    values,
    visits,
    states,
    rewards,
    *,
    alpha,
    gamma,
    trace_decay,
    terminated,
):
    """Fit every visit to its lambda-return using one frozen value snapshot."""
    targets = lambda_returns(
        rewards,
        values[np.asarray(states, dtype=int)],
        gamma,
        trace_decay,
        terminated=terminated,
    )
    _update_values(values, visits, states, targets, alpha)


def q_learning_error(
    q: NDArray,
    pair: tuple[int, int],
    transition: tuple[int, float, bool],
    gamma: float,
) -> float:
    """One-step Q-learning TD error for a sampled or model-generated transition."""
    successor, reward, terminated = transition
    target = reward if terminated else reward + gamma * q[successor].max()
    return target - q[pair]


def sarsa_target(reward, gamma, next_values, next_action):
    """Bootstrap from the next action sampled by the behavior policy."""
    return reward + gamma * next_values[next_action]


def expected_sarsa_target(reward, gamma, next_values, epsilon):
    """Average the successor action values under the epsilon-greedy policy."""
    probabilities = epsilon_greedy_probabilities(next_values, epsilon)
    return reward + gamma * (probabilities @ next_values)


def train_control_episode(
    mdp,
    q,
    counts,
    action_rng,
    transition_rng,
    *,
    method,
    alpha,
    epsilon,
    gamma,
    max_episode_steps,
):
    """Update one Q table after each real transition, including the step at a cutoff."""
    if method not in CONTROL_METHODS:
        raise ValueError(f"Unsupported tabular control method: {method}")
    state, action = mdp.start_state, None
    score, length, terminated = 0.0, 0, False
    for length in range(1, max_episode_steps + 1):
        if action is None:
            action = sample_epsilon_greedy_action(q[state], epsilon, action_rng)
        pair = (state, action)
        transition = mdp.sample(state, action, transition_rng)
        successor, reward, terminated = transition
        next_action = None
        if terminated:
            delta = reward - q[pair]
        elif method == "sarsa":
            next_action = sample_epsilon_greedy_action(
                q[successor], epsilon, action_rng
            )
            delta = sarsa_target(reward, gamma, q[successor], next_action) - q[pair]
        elif method == "expected_sarsa":
            delta = (
                expected_sarsa_target(reward, gamma, q[successor], epsilon) - q[pair]
            )
        else:  # Q-learning bootstraps from the maximum in the same table.
            delta = q_learning_error(q, pair, transition, gamma)
        q[pair] += alpha * delta
        counts[pair] += 1
        score += reward
        # Sarsa carries its sampled bootstrap action into the next interaction.
        state, action = successor, next_action
        if terminated:
            break
    return score, length, state, terminated
