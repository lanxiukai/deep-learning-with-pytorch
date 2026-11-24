"""Shared action selection, trajectory targets, and eligibility updates."""

from collections.abc import Hashable, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray


def random_argmax(values: NDArray, rng: np.random.Generator) -> int:
    """Choose uniformly among exactly tied maximum scores."""
    # values typically (A,) [action scores], values.max() scalar
    candidates = np.flatnonzero(values == values.max())  # (K,) flat indices of maxima
    return int(rng.choice(candidates))  # scalar index, uniform over K candidates


def epsilon_greedy_probabilities(values: NDArray, epsilon: float) -> NDArray:
    """Return probabilities along the last axis, including exploration ties."""
    values = np.asarray(values, dtype=float)
    tied = values == values.max(axis=-1, keepdims=True)
    return epsilon / values.shape[-1] + (1 - epsilon) * tied / tied.sum(
        axis=-1, keepdims=True
    )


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


def discounted_returns(
    rewards: ArrayLike, gamma: float, *, tail_value: float = 0.0
) -> NDArray:
    """Return every discounted suffix, with an explicit continuation boundary.

    Full-return Monte Carlo uses tail_value=0 only after true termination.
    A finite nonterminal fragment may instead bootstrap a supplied tail value.
    """
    # T-step reward sequence, rewards[t] = R_{t+1}
    reward_array = np.asarray(rewards, dtype=float)  # (T,)
    targets = np.empty(len(reward_array))  # (T,), targets[t] = G_t
    value = float(tail_value)  # G_T at the end of the input sequence
    for index in range(len(reward_array) - 1, -1, -1):  # index = T - 1, ..., 0
        value = reward_array[index] + gamma * value  # G_t = R_{t+1} + gamma * G_{t+1}
        targets[index] = value
    return targets


def discounted_target(
    rewards: ArrayLike, gamma: float, *, bootstrap_value: float = 0.0
) -> float:
    """A short n-step reward window followed by an explicit bootstrap value."""
    targets = discounted_returns(rewards, gamma, tail_value=bootstrap_value)
    return float(targets[0]) if targets.size else float(bootstrap_value)


def visit_indices(keys: Sequence[Hashable], *, first_visit: bool) -> list[int]:
    """Find first visits in forward time, or retain all visits."""
    indices, seen = [], set()
    for index, key in enumerate(keys):
        if not first_visit or key not in seen:
            indices.append(index)
        seen.add(key)
    return indices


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


def advance_trace(
    traces: NDArray,
    state: int,
    gamma: float,
    trace_decay: float,
    *,
    kind: str,
) -> None:
    """Decay a state trace, then accumulate or replace the current eligibility."""
    traces *= gamma * trace_decay
    if kind == "accumulating":
        traces[state] += 1.0
    else:
        traces[state] = 1.0


def advance_action_trace(
    traces: NDArray, state: int, action: int, gamma: float, trace_decay: float
) -> None:
    """Decay then accumulate one state-action eligibility, including exact ties."""
    traces *= gamma * trace_decay
    traces[state, action] += 1.0
