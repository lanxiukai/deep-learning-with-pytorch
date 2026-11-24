"""Compare Math-RL Algorithms 5.2 (MC Exploring Starts) and 5.3 (MC epsilon-greedy).

ES chooses a uniform starting pair. Epsilon-greedy starts at the middle and
samples its first action from the current policy. Both sweep completed episodes
backward and use every visit, including repeats, to update Q and the policy.
After each episode, compare exact values from the middle under the learned
policy and the greedy policy extracted from Q.
"""

from pathlib import Path

import numpy as np
from tqdm import tqdm

from dl_utils.classical_rl.monte_carlo import compare_mc_control
from dl_utils.classical_rl.tabular import TabularMDP, random_walk
from dl_utils.filesystem.project_root import infer_project_root
from dl_utils.training.experiment_reporting import create_run

PROJECT_ROOT = infer_project_root()
OUTPUT_DIR = PROJECT_ROOT / "output/rl/classical_rl/mc_control_comparison"
NUM_NONTERMINAL = 7
SLIP_PROBABILITY = 0.2
GAMMA = 0.95
INITIAL_POLICY = (0.5, 0.5)  # Left, right.
INITIAL_Q = 0.0  # A scalar or a state-action table.
EPSILON_VALUES = (0.05, 0.2, 0.5)  # ES always runs once per seed.
NUM_RUNS = 20
NUM_EPISODES = 300
SEED = 42


def slippery_random_walk(num_nonterminal, slip_probability):
    """Return a TabularMDP with slips opposite to the chosen action.

    From an interior state, reverse the chosen direction with probability
    slip_probability. Left slips right and right slips left. Otherwise,
    move as chosen.
    """
    walk = random_walk(num_nonterminal)  # S = num_nonterminal + 2
    # walk.P (S, 2, S) [state, action, next state], actions left and right
    # reversed_moves[s, a, n] = walk.P[s, 1 - a, n]
    reversed_moves = walk.P[:, ::-1, :]
    # Chosen move with weight 1 - p, opposite move with p = slip_probability
    transitions = (1 - slip_probability) * walk.P + slip_probability * reversed_moves
    rewards = np.zeros_like(transitions)  # (S, 2, S)
    # [-2, :, -1] [state before right terminal, either action, right terminal]
    rewards[-2, :, -1] = 1.0
    return TabularMDP(transitions, rewards, walk.terminal, walk.start_state)


def _save_comparison(output, results):
    from dl_utils.plot._backend import pyplot as plt

    figure, axes = plt.subplots(
        1, 2, figsize=(11, 4.6), sharex=True, sharey=True, layout="constrained"
    )
    panels = (
        ("Learned policy", results["policy_start_values"]),
        ("Greedy policy from Q", results["greedy_start_values"]),
    )
    for axis, (title, curves) in zip(axes, panels, strict=True):
        for label, runs in zip(results["methods"], curves, strict=True):
            is_es = label == "MC Exploring Starts"
            axis.plot(
                results["completed_episodes"],
                runs.mean(axis=0),
                label=label,
                color="black" if is_es else None,
                linestyle="--" if is_es else "-",
            )
        axis.set(title=title, xlabel="Completed training episodes")
        axis.grid(alpha=0.25)
    num_runs = results["policy_start_values"].shape[1]
    figure.suptitle(f"MC control on a slippery random walk (mean of {num_runs} runs)")
    axes[0].set_ylabel("Expected discounted return from the middle")
    figure.legend(
        *axes[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncols=min(len(results["methods"]), 4),
    )
    figure.savefig(output / "comparison.png", dpi=160)
    plt.close(figure)


def main():
    mdp = slippery_random_walk(NUM_NONTERMINAL, SLIP_PROBABILITY)
    settings = {
        "epsilon_values": EPSILON_VALUES,
        "initial_policy": INITIAL_POLICY,
        "initial_q": INITIAL_Q,
        "gamma": GAMMA,
        "num_runs": NUM_RUNS,
        "num_episodes": NUM_EPISODES,
        "seed": SEED,
    }
    # One ES baseline plus one method per distinct epsilon label
    num_methods = 1 + len({f"ε = {epsilon}" for epsilon in EPSILON_VALUES})
    total_runs = num_methods * NUM_RUNS
    with tqdm(total=total_runs, desc="MC control comparison", unit="run") as progress:
        results = compare_mc_control(mdp, on_run_complete=progress.update, **settings)
    output = create_run(
        OUTPUT_DIR,
        {
            **settings,
            "task": "slippery_random_walk",
            "num_nonterminal": NUM_NONTERMINAL,
            "environment_start": mdp.start_state,
            "slip_probability": SLIP_PROBABILITY,
            "visit_rule": "Every visit, in reverse episode order",
            "episode_zero": "Value of the initial policy at the environment start",
            "evaluation_tie_rule": "Greedy execution takes the lowest maximizing action",
        },
        sources=[
            Path(__file__),
            Path("dl_utils/classical_rl/monte_carlo.py"),
            Path("dl_utils/classical_rl/tabular.py"),
            Path("dl_utils/classical_rl/dynamic_programming.py"),
            Path("dl_utils/classical_rl/experiment_support.py"),
            Path("dl_utils/filesystem/project_root.py"),
            Path("dl_utils/filesystem/directories.py"),
            Path("dl_utils/training/experiment_reporting.py"),
            Path("dl_utils/plot/_backend.py"),
        ],
        project_root=PROJECT_ROOT,
    )
    np.savez_compressed(output / "results.npz", **results)
    _save_comparison(output, results)
    print(output)
    return output


if __name__ == "__main__":
    main()
