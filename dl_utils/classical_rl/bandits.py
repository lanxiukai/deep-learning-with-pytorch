"""A stationary Bernoulli task and four direct action-selection/update rules.

Learners receive the number of arms and observed (action, reward) pairs. Only
the task and the experiment's evaluator know the true success probabilities.
"""

from collections.abc import Sequence
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from dl_utils.classical_rl.policies import random_argmax

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


def positive_integer(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer.")


def positive_number(value: float, name: str) -> None:
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive.")


def softmax(preferences: FloatArray) -> FloatArray:
    """Subtract the largest preference before exponentiating."""
    weights = np.exp(preferences - preferences.max())
    return weights / weights.sum()


class BernoulliBandit:
    """Each pull observes one independent binary reward from the chosen arm."""

    def __init__(self, probabilities: Sequence[float]):
        self.probabilities = np.array(probabilities, dtype=np.float64, copy=True)
        if self.probabilities.ndim != 1 or self.probabilities.size < 1:
            raise ValueError(
                "probabilities must be a nonempty one-dimensional sequence."
            )
        if not np.all(np.isfinite(self.probabilities)) or np.any(
            (self.probabilities < 0) | (self.probabilities > 1)
        ):
            raise ValueError("Every Bernoulli success probability must lie in [0, 1].")
        self.probabilities.setflags(write=False)

    @property
    def num_arms(self) -> int:
        return int(self.probabilities.size)

    def sample(self, action: int, reward_rng: np.random.Generator) -> int:
        if not 0 <= action < self.num_arms:
            raise ValueError("action must index an arm.")
        return int(reward_rng.random() < self.probabilities[action])


class EpsilonGreedy:
    """Uniform exploration; sample-average values with uniform greedy ties."""

    def __init__(self, num_arms: int, epsilon: float):
        positive_integer(num_arms, "num_arms")
        if not np.isfinite(epsilon) or not 0 <= epsilon <= 1:
            raise ValueError("epsilon must lie in [0, 1].")
        self.epsilon = epsilon
        self.counts = np.zeros(num_arms, dtype=np.int64)
        self.values = np.zeros(num_arms, dtype=np.float64)

    def select_action(self, action_rng: np.random.Generator) -> int:
        if action_rng.random() < self.epsilon:
            return int(action_rng.integers(self.values.size))
        return random_argmax(self.values, action_rng)

    def update(self, action: int, reward: int) -> None:
        self.counts[action] += 1
        self.values[action] += (reward - self.values[action]) / self.counts[action]

    def state(self) -> dict:
        return {"counts": self.counts.tolist(), "values": self.values.tolist()}


class ConstantStepEpsilonGreedy(EpsilonGreedy):
    """Reuse epsilon-greedy selection while tracking rewards with fixed alpha."""

    def __init__(self, num_arms: int, epsilon: float, step_size: float):
        super().__init__(num_arms, epsilon)
        if not np.isfinite(step_size) or not 0 < step_size <= 1:
            raise ValueError("step_size must lie in (0, 1].")
        self.step_size = step_size

    def update(self, action: int, reward: int) -> None:
        self.counts[action] += 1
        self.values[action] += self.step_size * (reward - self.values[action])


class UCB1:
    """Pull every arm once, then use the UCB1 radius for [0, 1] rewards."""

    def __init__(self, num_arms: int):
        positive_integer(num_arms, "num_arms")
        self.counts = np.zeros(num_arms, dtype=np.int64)
        self.values = np.zeros(num_arms, dtype=np.float64)

    def select_action(self, action_rng: np.random.Generator) -> int:
        unvisited = np.flatnonzero(self.counts == 0)
        if unvisited.size:
            return int(unvisited[0])  # Initialization has an explicit index order.
        time_step = int(self.counts.sum())  # Number of observations before acting.
        scores = self.values + np.sqrt(2 * np.log(time_step + 1) / self.counts)
        return random_argmax(scores, action_rng)

    def update(self, action: int, reward: int) -> None:
        self.counts[action] += 1
        self.values[action] += (reward - self.values[action]) / self.counts[action]

    def state(self) -> dict:
        return {"counts": self.counts.tolist(), "values": self.values.tolist()}


class ThompsonSampling:
    """Sample unknown Bernoulli means from independent Beta posteriors."""

    def __init__(self, num_arms: int, prior_alpha: float, prior_beta: float):
        positive_integer(num_arms, "num_arms")
        positive_number(prior_alpha, "prior_alpha")
        positive_number(prior_beta, "prior_beta")
        self.alpha = np.full(num_arms, prior_alpha, dtype=np.float64)
        self.beta = np.full(num_arms, prior_beta, dtype=np.float64)

    def select_action(self, action_rng: np.random.Generator) -> int:
        sampled_means = action_rng.beta(self.alpha, self.beta)
        return random_argmax(sampled_means, action_rng)

    def update(self, action: int, reward: int) -> None:
        self.alpha[action] += reward
        self.beta[action] += 1 - reward

    def state(self) -> dict:
        return {"alpha": self.alpha.tolist(), "beta": self.beta.tolist()}


class GradientBandit:
    """Softmax preferences; the baseline contains only previous rewards."""

    def __init__(self, num_arms: int, step_size: float):
        positive_integer(num_arms, "num_arms")
        positive_number(step_size, "step_size")
        self.step_size = step_size
        self.preferences = np.zeros(num_arms, dtype=np.float64)
        self.baseline = 0.0
        self.observations = 0

    def select_action(self, action_rng: np.random.Generator) -> int:
        probabilities = softmax(self.preferences)
        return int(action_rng.choice(self.preferences.size, p=probabilities))

    def update(self, action: int, reward: int) -> None:
        # Preferences have not changed since selection, so this is the old policy.
        probabilities = softmax(self.preferences)
        advantage = reward - self.baseline
        self.preferences -= self.step_size * advantage * probabilities
        self.preferences[action] += self.step_size * advantage
        # Incorporate this reward only after using the prior-reward baseline.
        self.observations += 1
        self.baseline += (reward - self.baseline) / self.observations

    def state(self) -> dict:
        return {
            "preferences": self.preferences.tolist(),
            "probabilities": softmax(self.preferences).tolist(),
            "baseline": self.baseline,
            "observations": self.observations,
        }


class Learner(Protocol):
    def select_action(self, action_rng: np.random.Generator) -> int: ...

    def update(self, action: int, reward: int) -> None: ...

    def state(self) -> dict: ...
