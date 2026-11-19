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
    difference = features - gamma * bootstrap_mask[:, None] * next_features
    return features.T @ difference / len(features), features.T @ rewards / len(features)


def solve_moments(matrix, vector, ridge=0.0):
    """Solve (A+ridge*I)w=b; report both original and perturbed residuals."""
    matrix, vector = np.asarray(matrix, dtype=float), np.asarray(vector, dtype=float)
    rank = int(np.linalg.matrix_rank(matrix))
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
