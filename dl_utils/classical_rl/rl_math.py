"""Policy probabilities, action selection and discounted returns."""

import numpy as np
from numpy.typing import ArrayLike, NDArray


def initial_policy_table(
    shape: tuple[int, int], probabilities: ArrayLike | None = None
) -> NDArray:
    """Build an independent (state, action) table from one action row or a full policy."""
    # shape (S, A) [state, action]
    if probabilities is None:
        return np.full(shape, 1 / shape[1])  # pi(a | s) = 1 / A
    # Shared action row (A,) or (1, A), or full policy (S, A)
    policy = np.broadcast_to(np.asarray(probabilities, dtype=float), shape)  # (S, A)
    # (S, A) / (S, 1) row sums -> (S, A)
    return policy / policy.sum(axis=1, keepdims=True)


def softmax(preferences):
    """Convert a vector of action preferences to probabilities."""
    weights = np.exp(preferences - preferences.max())
    return weights / weights.sum()


def random_argmax(values: NDArray, rng: np.random.Generator) -> int:
    """Choose uniformly among exactly tied maximum scores."""
    # values typically (A,) [action scores], values.max() scalar
    candidates = np.flatnonzero(values == values.max())  # (K,) flat indices of maxima
    return int(rng.choice(candidates))  # scalar index, uniform over K candidates


def epsilon_greedy_probabilities(values: NDArray, epsilon: float) -> NDArray:
    """Return probabilities along the last axis, including exploration ties."""
    # values (..., A) [action values], typically (A,) or (S, A)
    values = np.asarray(values, dtype=float)
    # Row max (..., 1) broadcasts -> tied (..., A) bool [all maximizers]
    tied = values == values.max(axis=-1, keepdims=True)
    # tied.sum(...) (..., 1) [K maximizers per row]
    # Output (..., A) [epsilon / A each, plus (1 - epsilon) / K per maximizer]
    return epsilon / values.shape[-1] + (1 - epsilon) * tied / tied.sum(
        axis=-1, keepdims=True
    )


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


def max_value_difference(values: NDArray, other_values: NDArray) -> np.number | NDArray:
    """Compute max_s |v(s) - w(s)| with the state axis last."""
    # Broadcasted difference (..., S) -> (...), scalar for (S,)
    return np.max(np.abs(values - other_values), axis=-1)
