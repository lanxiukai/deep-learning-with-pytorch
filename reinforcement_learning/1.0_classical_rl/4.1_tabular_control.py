"""Compare Sarsa, Expected Sarsa and online off-policy Q-learning on cliff walking.

All three use epsilon-greedy behavior. Sarsa uses the next sampled action,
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
GAMMA = 1.0
EPSILON = 0.1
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
    unsupported = method_ids.keys() - CONTROL_METHODS.keys()
    if unsupported:
        raise ValueError(
            f"Unsupported tabular control methods: {', '.join(sorted(unsupported))}"
        )
    mean_returns = {}
    for method, method_id in method_ids.items():
        totals = np.zeros(num_episodes)
        for run in range(num_runs):
            action_rng, transition_rng, _ = make_rngs(base_seed, run, method_id)
            q = np.zeros((mdp.num_states, mdp.num_actions))
            for episode in range(num_episodes):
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
                on_run_complete(1)
        mean_returns[method] = totals / num_runs
    return mean_returns


def _save_training_plot(output, curves):
    from dl_utils.plot._backend import pyplot as plt

    figure, axis = plt.subplots(figsize=(8, 4.5), layout="constrained")
    for method, values in curves.items():
        episodes = range(1, len(values) + 1)
        axis.plot(
            episodes, values, label=method, marker="o" if len(values) == 1 else None
        )
    axis.set_yscale("symlog", linthresh=1, base=2)
    axis.yaxis.set_major_formatter("{x:g}")
    axis.set(
        title="Cliff walking",
        xlabel="Training episode",
        ylabel="Mean undiscounted episode return (symlog scale)",
    )
    axis.grid(alpha=0.25)
    axis.legend()
    figure.savefig(output / "training.png", dpi=160)
    plt.close(figure)


def main():
    mdp = cliff_walking(ROWS, COLS)
    with tqdm(
        total=NUM_RUNS * len(CONTROL_METHODS), desc="Tabular control", unit="run"
    ) as progress:
        curves = run_tabular_control(
            mdp,
            base_seed=SEED,
            method_ids=CONTROL_METHODS,
            alpha=ALPHA,
            epsilon=EPSILON,
            gamma=GAMMA,
            num_runs=NUM_RUNS,
            num_episodes=NUM_EPISODES,
            max_episode_steps=MAX_EPISODE_STEPS,
            on_run_complete=progress.update,
        )
    reset_dir(OUTPUT_DIR)
    _save_training_plot(OUTPUT_DIR, curves)
    print(OUTPUT_DIR / "training.png")
    return OUTPUT_DIR


if __name__ == "__main__":
    main()
