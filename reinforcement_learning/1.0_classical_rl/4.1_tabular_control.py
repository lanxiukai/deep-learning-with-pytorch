"""Compare Sarsa, Expected Sarsa and online Q-learning at several exploration rates.

Every episode starts in the bottom-left cell. Falling off the cliff costs 100
and returns the agent to that cell. Reaching the bottom-right goal ends the episode.
All three methods use epsilon-greedy behavior. Sarsa uses the next sampled action,
Expected Sarsa averages over the behavior policy, and Q-learning uses the
largest successor action value. If an episode hits the step cap before
termination, the return sums the observed rewards and the last update bootstraps.
"""

import numpy as np
from tqdm import tqdm

from dl_utils.classical_rl.experiment_support import make_rngs
from dl_utils.classical_rl.tabular import cliff_walking
from dl_utils.classical_rl.temporal_difference import train_control_episode
from dl_utils.filesystem.directories import reset_dir
from dl_utils.filesystem.project_root import infer_project_root

OUTPUT_DIR = infer_project_root() / "output/rl/classical_rl/tabular_control"
NUM_RUNS = 20
NUM_EPISODES = 300
MAX_EPISODE_STEPS = 500
ROWS, COLS = 4, 12
ALPHA = 0.5
GAMMA = 1.0  # Count every step and cliff penalty until the goal.
EPSILON_VALUES = (0.01, 0.10, 0.30)
SEED = 42
# Stable RNG stream IDs keep each method reproducible independently of run order.
CONTROL_METHODS = {"sarsa": 4100, "expected_sarsa": 4101, "q_learning": 4102}


def run_tabular_control(
    mdp,
    *,
    base_seed,
    method_ids,
    alpha,
    epsilon,
    gamma,
    num_runs,
    num_episodes,
    max_episode_steps,
    on_run_complete=None,
):
    """Average the undiscounted return at each training episode across runs."""
    # method_ids [method name -> algorithm ID for RNG seeding]
    unsupported = method_ids.keys() - CONTROL_METHODS.keys()
    if unsupported:
        raise ValueError(
            f"Unsupported tabular control methods: {', '.join(sorted(unsupported))}"
        )
    # mean_returns[method] (num_episodes,) [mean score per episode across runs]
    mean_returns = {}
    for method, method_id in method_ids.items():
        # totals[episode] [score sum across runs for this episode index]
        totals = np.zeros(num_episodes)  # (num_episodes,)
        for run in range(num_runs):
            action_rng, transition_rng, _ = make_rngs(base_seed, run, method_id)
            # q (S, A) [one table per run, updated in place across episodes]
            q = np.zeros((mdp.num_states, mdp.num_actions))
            for episode in range(num_episodes):
                # train_control_episode returns () [undiscounted episode score]
                totals[episode] += train_control_episode(
                    mdp,
                    q,
                    action_rng,
                    transition_rng,
                    method=method,
                    alpha=alpha,
                    epsilon=epsilon,
                    gamma=gamma,
                    max_episode_steps=max_episode_steps,
                )
            if on_run_complete is not None:
                on_run_complete(1)  # one completed run for this method
        mean_returns[method] = totals / num_runs
    return mean_returns


def _save_training_plot(output, curves_by_epsilon):
    from dl_utils.plot._backend import pyplot as plt

    panels = len(curves_by_epsilon)
    figure, (axes,) = plt.subplots(
        1,
        panels,
        squeeze=False,
        sharex=True,
        sharey=True,
        figsize=(max(6, 4.3 * panels), 4.5),
        layout="constrained",
    )
    labels = {
        "sarsa": "Sarsa",
        "expected_sarsa": "Expected Sarsa",
        "q_learning": "Q-learning",
    }
    for axis, (epsilon, curves) in zip(axes, curves_by_epsilon.items(), strict=True):
        for method, values in curves.items():
            axis.plot(
                range(1, len(values) + 1),
                values,
                label=labels[method],
                marker="o" if len(values) == 1 else None,
            )
        axis.set_title(rf"$\epsilon = {epsilon:g}$")
        axis.grid(alpha=0.25)
    axes[0].set_yscale("symlog", linthresh=1, base=2)
    axes[0].yaxis.set_major_formatter("{x:g}")
    axes[0].legend(loc="lower right")
    figure.suptitle("Cliff walking from the bottom-left corner")
    figure.supxlabel("Training episode")
    figure.supylabel("Mean undiscounted episode return (symlog scale)")
    figure.savefig(output / "training.png", dpi=160)
    plt.close(figure)


def main():
    mdp = cliff_walking(ROWS, COLS)
    epsilons = tuple(dict.fromkeys(EPSILON_VALUES))
    if not epsilons or not all(0 <= epsilon <= 1 for epsilon in epsilons):
        raise ValueError("Choose at least one exploration rate in [0, 1].")
    total_runs = len(epsilons) * len(CONTROL_METHODS) * NUM_RUNS
    with tqdm(total=total_runs, desc="Tabular control", unit="run") as progress:
        # Restart each epsilon from zero Q with the same RNG streams for each method/run.
        curves_by_epsilon = {
            epsilon: run_tabular_control(
                mdp,
                base_seed=SEED,
                method_ids=CONTROL_METHODS,
                alpha=ALPHA,
                epsilon=epsilon,
                gamma=GAMMA,
                num_runs=NUM_RUNS,
                num_episodes=NUM_EPISODES,
                max_episode_steps=MAX_EPISODE_STEPS,
                on_run_complete=progress.update,
            )
            for epsilon in epsilons
        }
    reset_dir(OUTPUT_DIR)
    _save_training_plot(OUTPUT_DIR, curves_by_epsilon)
    print(OUTPUT_DIR / "training.png")
    return OUTPUT_DIR


if __name__ == "__main__":
    main()
