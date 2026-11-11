"""Finite-action probabilities with explicit, uniform exact ties."""

import numpy as np
from numpy.typing import NDArray


def random_argmax(values: NDArray, rng: np.random.Generator) -> int:
    """Choose uniformly among exactly tied maximum scores."""
    candidates = np.flatnonzero(values == values.max())
    return int(rng.choice(candidates))


def epsilon_greedy_probabilities(values: NDArray, epsilon: float) -> NDArray:
    """Return probabilities along the last axis, including exploration ties."""
    values = np.asarray(values, dtype=float)
    if values.ndim < 1 or values.shape[-1] == 0 or not np.isfinite(values).all():
        raise ValueError("values must contain finite action scores.")
    if not np.isfinite(epsilon) or not 0 <= epsilon <= 1:
        raise ValueError("epsilon must lie in [0, 1].")
    tied = values == values.max(axis=-1, keepdims=True)
    return epsilon / values.shape[-1] + (1 - epsilon) * tied / tied.sum(
        axis=-1, keepdims=True
    )
