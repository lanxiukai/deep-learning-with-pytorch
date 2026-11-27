"""Four action-selection rules on one fixed, independent 10-arm Bernoulli task.

Edit the constants below, then run from the repository root:
    uv run --locked --no-sync python reinforcement_learning/1.0_classical_rl/1.0_bandit_comparison.py

Each algorithm saves two PNGs: average reward and optimal-action percentage.
Each line uses a different parameter setting. Both metrics average independent
runs at each step, including exploration. Reruns replace the eight named PNGs.
Only NumPy, Matplotlib, and tqdm are needed. No data downloads or GPU are required.
"""

from pathlib import Path

import numpy as np
from tqdm import tqdm

from dl_utils.classical_rl.bandits import (
    UCB,
    EpsilonGreedy,
    GradientBandit,
    ThompsonSampling,
)
from dl_utils.filesystem.directories import reset_dir

OUTPUT_DIR = (
    Path(__file__).resolve().parents[2] / "output/rl/classical_rl/multi_armed_bandit"
)
PROBABILITIES = (0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.65, 0.70, 0.75, 0.80)
NUM_RUNS = 100
NUM_STEPS = 5000
SEED = 42

EPSILONS = (0.0, 0.01, 0.1)
UCB_COEFFICIENTS = (0.5, np.sqrt(2), 2.0)
THOMPSON_PRIORS = ((0.5, 0.5), (1.0, 1.0), (5.0, 5.0))
GRADIENT_STEP_SIZES = (0.01, 0.1, 0.4)


def simulate(learner_type, *, progress=None, **parameters):
    """Average reward and optimal-action frequency for one parameter setting."""
    probabilities = np.asarray(PROBABILITIES, dtype=float)  # (K,), default K=10.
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
    from dl_utils.plot.curves import save_bandit_curves

    save_bandit_curves(
        OUTPUT_DIR,
        algorithm,
        title,
        curves,
        num_steps=NUM_STEPS,
        num_arms=len(PROBABILITIES),
        num_runs=NUM_RUNS,
    )


def main():
    reset_dir(OUTPUT_DIR)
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
