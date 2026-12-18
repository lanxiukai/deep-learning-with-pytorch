"""Action selection and learning updates for Bernoulli bandits."""

import numpy as np

from dl_utils.classical_rl.rl_math import random_argmax, softmax


class EpsilonGreedy:
    """Explore uniformly with probability epsilon; estimate sample means."""

    def __init__(self, num_arms, epsilon):
        self.epsilon = epsilon
        self.counts = np.zeros(num_arms, dtype=int)  # (K,)
        self.values = np.zeros(num_arms)  # (K,)

    def select_action(self, rng):
        if rng.random() < self.epsilon:
            return int(rng.integers(self.values.size))
        return random_argmax(self.values, rng)

    def update(self, action, reward):
        self.counts[action] += 1
        self.values[action] += (reward - self.values[action]) / self.counts[action]


class UCB:
    """Sample every arm once, then use Q + c * sqrt(log(t + 1) / N).

    c=sqrt(2) gives the UCB1 bonus for rewards in [0, 1].
    """

    def __init__(self, num_arms, c=2**0.5):
        self.c = c
        self.counts = np.zeros(num_arms, dtype=int)
        self.values = np.zeros(num_arms)

    def select_action(self, rng):
        unvisited = np.flatnonzero(self.counts == 0)
        if unvisited.size:
            return int(unvisited[0])
        t = self.counts.sum()  # Number of pulls before the current action.
        scores = self.values + self.c * np.sqrt(np.log(t + 1) / self.counts)
        return random_argmax(scores, rng)

    def update(self, action, reward):
        self.counts[action] += 1
        self.values[action] += (reward - self.values[action]) / self.counts[action]


class ThompsonSampling:
    """Draw one Bernoulli success probability per arm from its Beta posterior."""

    def __init__(self, num_arms, prior_alpha=1.0, prior_beta=1.0):
        self.alpha = np.full(num_arms, prior_alpha, dtype=float)
        self.beta = np.full(num_arms, prior_beta, dtype=float)

    def select_action(self, rng):
        return random_argmax(rng.beta(self.alpha, self.beta), rng)

    def update(self, action, reward):
        self.alpha[action] += reward
        self.beta[action] += 1 - reward


class GradientBandit:
    """Learn softmax preferences using the mean of previous rewards as baseline."""

    def __init__(self, num_arms, step_size):
        self.step_size = step_size
        self.preferences = np.zeros(num_arms)
        self.probabilities = np.full(num_arms, 1.0 / num_arms)
        self.baseline = 0.0
        self.reward_count = 0

    def select_action(self, rng):
        return int(rng.choice(self.probabilities.size, p=self.probabilities))

    def update(self, action, reward):
        advantage = reward - self.baseline
        self.preferences -= self.step_size * advantage * self.probabilities
        self.preferences[action] += self.step_size * advantage
        self.probabilities = softmax(self.preferences)
        # Update the baseline last, after using only past rewards above.
        self.reward_count += 1
        self.baseline += advantage / self.reward_count
