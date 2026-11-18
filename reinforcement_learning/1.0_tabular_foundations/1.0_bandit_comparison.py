"""Four action-selection rules on one fixed, independent 10-arm Bernoulli task.

Edit the constants below, then run from the repository root:
    uv run --locked --no-sync python reinforcement_learning/1.0_tabular_foundations/1.0_bandit_comparison.py

Each algorithm saves two PNGs: average reward and optimal-action percentage.
Each line uses a different parameter setting. Both metrics average independent
runs at each step, including exploration. Reruns replace the eight named PNGs.
Only NumPy, Matplotlib, and tqdm are needed. No data downloads or GPU are required.
"""

from pathlib import Path

import numpy as np
from tqdm import tqdm

OUTPUT_DIR = (
    Path(__file__).resolve().parents[2]
    / "output/reinforcement_learning/multi_armed_bandit"
)
PROBABILITIES = (0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.65, 0.70, 0.75, 0.80)
NUM_RUNS = 100
NUM_STEPS = 5000
SEED = 42

EPSILONS = (0.0, 0.01, 0.1)
UCB_COEFFICIENTS = (0.5, np.sqrt(2), 2.0)
THOMPSON_PRIORS = ((0.5, 0.5), (1.0, 1.0), (5.0, 5.0))
GRADIENT_STEP_SIZES = (0.01, 0.1, 0.4)


def random_argmax(values, rng):
    """Break exact maximum ties uniformly, avoiding a preferred arm index."""
    return int(rng.choice(np.flatnonzero(values == values.max())))


def softmax(preferences):
    weights = np.exp(preferences - preferences.max())
    return weights / weights.sum()


class EpsilonGreedy:
    """Explore uniformly with probability epsilon; estimate sample means."""

    def __init__(self, num_arms, epsilon):
        if not 0 <= epsilon <= 1:
            raise ValueError("epsilon must lie in [0, 1].")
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
        if not np.isfinite(c) or c < 0:
            raise ValueError("c must be finite and nonnegative.")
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
        if (
            not np.isfinite([prior_alpha, prior_beta]).all()
            or min(prior_alpha, prior_beta) <= 0
        ):
            raise ValueError("Beta prior parameters must be finite and positive.")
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
        if not np.isfinite(step_size) or step_size <= 0:
            raise ValueError("step_size must be finite and positive.")
        self.step_size = step_size
        self.preferences = np.zeros(num_arms)
        self.baseline = 0.0
        self.observations = 0

    def select_action(self, rng):
        return int(rng.choice(self.preferences.size, p=softmax(self.preferences)))

    def update(self, action, reward):
        probabilities = softmax(self.preferences)  # Policy used to select action.
        advantage = reward - self.baseline
        self.preferences -= self.step_size * advantage * probabilities
        self.preferences[action] += self.step_size * advantage
        # Update the baseline last, after using only past rewards above.
        self.observations += 1
        self.baseline += (reward - self.baseline) / self.observations


def simulate(learner_type, *, progress=None, **parameters):
    """Return two (T,) curves by averaging (R, T) observations over runs."""
    probabilities = np.asarray(PROBABILITIES, dtype=float)  # (K,), default K=10.
    if (
        probabilities.ndim != 1
        or probabilities.size == 0
        or not np.isfinite(probabilities).all()
        or np.any((probabilities < 0) | (probabilities > 1))
        or NUM_RUNS < 1
        or NUM_STEPS < 1
    ):
        raise ValueError(
            "Require valid arm probabilities and positive run/step counts."
        )
    rewards = np.empty((NUM_RUNS, NUM_STEPS), dtype=np.int8)  # (R, T)
    optimal_actions = np.empty_like(rewards, dtype=bool)  # (R, T)
    best_probability = probabilities.max()
    for run in range(NUM_RUNS):
        # Repeat settings with matched seeds; runs and action/reward streams differ.
        action_rng = np.random.default_rng([SEED, run, 0])
        reward_rng = np.random.default_rng([SEED, run, 1])
        learner = learner_type(probabilities.size, **parameters)
        for step in range(NUM_STEPS):
            action = learner.select_action(action_rng)
            reward = int(reward_rng.random() < probabilities[action])
            learner.update(action, reward)
            rewards[run, step] = reward
            optimal_actions[run, step] = probabilities[action] == best_probability
        if progress is not None:
            progress.update(1)
    return rewards.mean(axis=0), 100 * optimal_actions.mean(axis=0)


def plot_curves(algorithm, title, curves):
    """Save one reward plot and one optimal-action plot for this algorithm."""
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    steps = np.arange(1, NUM_STEPS + 1)
    metrics = (
        ("average_reward", "Average reward", (0, 1)),
        ("optimal_action_percent", "Optimal action (%)", (0, 100)),
    )
    for index, (filename, ylabel, limits) in enumerate(metrics):
        figure, axis = plt.subplots(figsize=(8, 4.5))
        for label, values in curves.items():
            axis.plot(steps, values[index], label=label, linewidth=1)
        axis.set(
            xlabel="Step",
            ylabel=ylabel,
            xlim=(1, max(2, NUM_STEPS)),
            ylim=limits,
            title=f"{title} | {len(PROBABILITIES)} arms | {NUM_RUNS} independent runs",
        )
        axis.legend()
        axis.grid(alpha=0.25)
        figure.tight_layout()
        figure.savefig(OUTPUT_DIR / f"{algorithm}_{filename}.png", dpi=150)
        plt.close(figure)


def main():
    total_runs = NUM_RUNS * (
        len(EPSILONS)
        + len(UCB_COEFFICIENTS)
        + len(THOMPSON_PRIORS)
        + len(GRADIENT_STEP_SIZES)
    )
    with tqdm(total=total_runs, desc="Bandit simulations", unit="run") as progress:
        curves = {
            f"epsilon={epsilon:g}": simulate(
                EpsilonGreedy, epsilon=epsilon, progress=progress
            )
            for epsilon in EPSILONS
        }
        plot_curves("epsilon_greedy", "Epsilon-greedy", curves)

        curves = {
            f"c={c:.3g}": simulate(UCB, c=c, progress=progress)
            for c in UCB_COEFFICIENTS
        }
        plot_curves("ucb", "UCB", curves)

        curves = {
            f"Beta({alpha:g}, {beta:g})": simulate(
                ThompsonSampling, prior_alpha=alpha, prior_beta=beta, progress=progress
            )
            for alpha, beta in THOMPSON_PRIORS
        }
        plot_curves("thompson_sampling", "Thompson sampling", curves)

        curves = {
            f"step_size={step_size:g}": simulate(
                GradientBandit, step_size=step_size, progress=progress
            )
            for step_size in GRADIENT_STEP_SIZES
        }
        plot_curves("gradient_bandit", "Gradient bandit (mean baseline)", curves)

    print(f"Saved eight learning-curve PNGs in {OUTPUT_DIR}")
    return OUTPUT_DIR


if __name__ == "__main__":
    main()
