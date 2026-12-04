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
    """Compute one discounted return per reward in the supplied segment.

    tail_value supplies G_T at s_T, the state reached after receiving R_T.
    Use 0 when the return ends at s_T, or a value estimate V(s_T) to bootstrap.
    """
    # T = number of rewards. For local time t, rewards[t] = R_{t+1}.
    reward_array = np.asarray(rewards, dtype=float)  # (T,)
    targets = np.empty(len(reward_array))  # (T,), targets[t] = G_t
    value = float(tail_value)  # First update uses G_{T-1} = R_T + gamma * G_T.
    for t in range(len(reward_array) - 1, -1, -1):  # t = T - 1, ..., 0
        value = reward_array[t] + gamma * value  # G_t = R_{t+1} + gamma * G_{t+1}
        targets[t] = value
    return targets  # (T,)


def max_value_difference(values: NDArray, other_values: NDArray) -> np.number | NDArray:
    """Compute max_s |v(s) - w(s)| with the state axis last."""
    # Broadcasted difference (..., S) -> (...), scalar for (S,)
    return np.max(np.abs(values - other_values), axis=-1)
