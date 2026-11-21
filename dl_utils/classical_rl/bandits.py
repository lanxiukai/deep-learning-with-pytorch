"""Action selection, learning updates and Bernoulli bandit simulations."""

import numpy as np

from dl_utils.classical_rl.tabular_updates import random_argmax


def softmax(preferences):
    weights = np.exp(preferences - preferences.max())
    return weights / weights.sum()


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


def simulate_bandit(
    learner_type,
    probabilities,
    *,
    num_runs,
    num_steps,
    seed,
    on_run_complete=None,
    **parameters,
):
    """Return two (T,) curves by averaging (R, T) observations over runs."""
    probabilities = np.asarray(probabilities, dtype=float)  # (K,), default K=10.
    rewards = np.empty((num_runs, num_steps), dtype=np.int8)  # (R, T)
    optimal_actions = np.empty_like(rewards, dtype=bool)  # (R, T)
    best_probability = probabilities.max()
    for run in range(num_runs):
        # Repeat settings with matched seeds; runs and action/reward streams differ.
        action_rng = np.random.default_rng([seed, run, 0])
        reward_rng = np.random.default_rng([seed, run, 1])
        learner = learner_type(probabilities.size, **parameters)
        for step in range(num_steps):
            action = learner.select_action(action_rng)
            reward = int(reward_rng.random() < probabilities[action])
            learner.update(action, reward)
            rewards[run, step] = reward
            optimal_actions[run, step] = probabilities[action] == best_probability
        if on_run_complete is not None:
            on_run_complete(1)
    return rewards.mean(axis=0), 100 * optimal_actions.mean(axis=0)
