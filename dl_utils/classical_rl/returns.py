"""Finite trajectory targets; callers own sampling, table updates, and budgets."""

from collections.abc import Hashable, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray


def discounted_returns(
    rewards: ArrayLike, gamma: float, *, tail_value: float = 0.0
) -> NDArray:
    """Return every discounted suffix, with an explicit continuation boundary.

    Full-return Monte Carlo uses tail_value=0 only after true termination.
    A finite nonterminal fragment may instead bootstrap a supplied tail value.
    """
    reward_array = np.asarray(rewards, dtype=float)
    targets = np.empty(len(reward_array))
    value = float(tail_value)
    for index in range(len(reward_array) - 1, -1, -1):
        value = reward_array[index] + gamma * value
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


def suffix_importance_weights(
    target_probabilities: ArrayLike,
    behavior_probabilities: ArrayLike,
    *,
    skip_current: bool = False,
) -> NDArray:
    """Products of recorded action ratios: V includes t, Q begins at t+1.

    No clipping is applied. A zero target probability gives a zero suffix
    weight. An empty Q suffix has weight one.
    """
    target = np.asarray(target_probabilities, dtype=float)
    behavior = np.asarray(behavior_probabilities, dtype=float)
    weights = np.empty(len(target))
    weight = 1.0
    for index in range(len(target) - 1, -1, -1):
        if skip_current:
            weights[index] = weight
        weight *= target[index] / behavior[index]
        if not skip_current:
            weights[index] = weight
    return weights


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
