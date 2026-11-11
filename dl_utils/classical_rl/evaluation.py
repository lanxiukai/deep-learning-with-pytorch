"""Trajectory metrics and descriptive across-run statistics for bandits."""

from collections.abc import Sequence

import numpy as np

from dl_utils.classical_rl.bandits import BernoulliBandit, FloatArray, IntArray


def trajectory_metrics(
    actions: IntArray, rewards: IntArray, probabilities: Sequence[float]
) -> dict[str, FloatArray]:
    """Rebuild all learning metrics from (run, step) actions and rewards.

    Pseudo-regret uses selected true means, never a sampled oracle reward.
    Exactly tied maximum-probability arms all count as optimal actions.
    """
    means = BernoulliBandit(probabilities).probabilities
    if actions.ndim != 2 or actions.shape != rewards.shape or 0 in actions.shape:
        raise ValueError(
            "actions and rewards must have matching nonempty (run, step) shapes."
        )
    if not np.issubdtype(actions.dtype, np.integer) or np.any(
        (actions < 0) | (actions >= means.size)
    ):
        raise ValueError("Every action must be an integer arm index.")
    if not np.all((rewards == 0) | (rewards == 1)):
        raise ValueError("Bernoulli rewards must be 0 or 1.")
    optimal = means == means.max()
    pulls = np.arange(1, actions.shape[1] + 1)
    return {
        "cumulative_reward": rewards.cumsum(axis=1, dtype=np.float64),
        "cumulative_optimal_action_proportion": optimal[actions].cumsum(axis=1) / pulls,
        "cumulative_pseudo_regret": (means.max() - means[actions]).cumsum(axis=1),
    }


def curve_statistics(values: FloatArray) -> dict[str, FloatArray]:
    """Descriptive dispersion across independent full runs at each pull."""
    lower, upper = np.quantile(values, (0.1, 0.9), axis=0)
    return {
        "mean": values.mean(axis=0),
        "std": values.std(axis=0, ddof=1),
        "q10": lower,
        "q90": upper,
    }
