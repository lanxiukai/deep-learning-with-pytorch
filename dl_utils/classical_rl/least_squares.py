"""LSTD/LSTDQ moment construction and declared regularized linear solves.

These are sample moments, not Gram regression on squared sample TD errors.
Callers own the fixed data, target-policy snapshots and all outer algorithms.
"""

import numpy as np


def lstd_moments(features, next_features, rewards, bootstrap_mask, gamma):
    features, next_features = (
        np.asarray(features, dtype=float),
        np.asarray(next_features, dtype=float),
    )
    rewards, bootstrap_mask = (
        np.asarray(rewards, dtype=float),
        np.asarray(bootstrap_mask, dtype=float),
    )
    if (
        features.ndim != 2
        or len(features) < 1
        or features.shape != next_features.shape
        or rewards.shape != (len(features),)
        or bootstrap_mask.shape != rewards.shape
    ):
        raise ValueError("Need matching [N,d] features and [N] rewards/masks.")
    if (
        not all(
            np.isfinite(array).all()
            for array in (features, next_features, rewards, bootstrap_mask)
        )
        or not np.all((bootstrap_mask == 0) | (bootstrap_mask == 1))
        or not 0 <= gamma <= 1
    ):
        raise ValueError(
            "Moments require finite data, binary continuation and valid gamma."
        )
    difference = features - gamma * bootstrap_mask[:, None] * next_features
    return features.T @ difference / len(features), features.T @ rewards / len(features)


def solve_moments(matrix, vector, ridge=0.0):
    """Solve (A+ridge*I)w=b; report both original and perturbed residuals."""
    matrix, vector = np.asarray(matrix, dtype=float), np.asarray(vector, dtype=float)
    if (
        matrix.ndim != 2
        or matrix.shape[0] != matrix.shape[1]
        or vector.shape != (len(matrix),)
        or not np.isfinite(matrix).all()
        or not np.isfinite(vector).all()
        or not np.isfinite(ridge)
        or ridge < 0
    ):
        raise ValueError("Need a finite square system and nonnegative finite ridge.")
    rank = int(np.linalg.matrix_rank(matrix))
    if ridge == 0 and rank < len(matrix):
        raise np.linalg.LinAlgError(
            "The unregularized empirical moment system is rank-deficient."
        )
    regularized = matrix + ridge * np.eye(len(matrix))
    weights = np.linalg.solve(regularized, vector)
    condition = float(np.linalg.cond(matrix))
    return weights, {
        "rank": rank,
        "dimension": len(matrix),
        "condition": condition if np.isfinite(condition) else None,
        "regularized_condition": float(np.linalg.cond(regularized)),
        "ridge": ridge,
        "original_moment_residual": float(np.linalg.norm(matrix @ weights - vector)),
        "regularized_residual": float(np.linalg.norm(regularized @ weights - vector)),
        "asymmetry_norm": float(np.linalg.norm(matrix - matrix.T)),
    }
