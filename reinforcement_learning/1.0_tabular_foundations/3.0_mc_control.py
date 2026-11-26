"""Compare exploring starts, epsilon-greedy and off-policy Monte Carlo control.

ES chooses a uniform starting pair. The other methods start in the middle.
Off-policy MC fixes an epsilon-greedy behavior policy for each episode and
learns a greedy target with weighted importance sampling. The panels evaluate
the learned policy and the greedy policy from Q. For off-policy MC they coincide.
"""

import numpy as np
from tqdm import tqdm

from dl_utils.classical_rl.monte_carlo import compare_mc_control
from dl_utils.classical_rl.tabular import TabularMDP, random_walk
from dl_utils.filesystem.project_root import infer_project_root
from dl_utils.training.experiment_reporting import create_run

PROJECT_ROOT = infer_project_root()
OUTPUT_DIR = PROJECT_ROOT / "output/rl/classical_rl/mc_control"
NUM_NONTERMINAL = 7
SLIP_PROBABILITY = 0.2
GAMMA = 0.95
INITIAL_POLICY = (0.5, 0.5)  # Left, right.
INITIAL_Q = 0.0  # A scalar or a state-action table.
EPSILON_VALUES = (0.05, 0.2, 0.5)  # On-policy epsilon-greedy runs.
OFF_POLICY_EPSILON_VALUES = EPSILON_VALUES  # Behavior exploration (0 < epsilon < 1).
NUM_RUNS = 20
NUM_EPISODES = 1000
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
    colors = {}
    for axis, (title, curves) in zip(axes, panels, strict=True):
        for label, runs in zip(results["methods"], curves, strict=True):
            if label == "MC Exploring Starts":
                color, style = "black", "--"
            else:
                epsilon_label = label.removeprefix("Off-policy MC (").removesuffix(")")
                color = colors.setdefault(epsilon_label, f"C{len(colors)}")
                style = "-" if label == epsilon_label else "-."
            axis.plot(
                results["completed_episodes"],
                runs.mean(axis=0),
                color=color,
                linestyle=style,
                label=label,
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
        "off_policy_epsilon_values": OFF_POLICY_EPSILON_VALUES,
        "initial_policy": INITIAL_POLICY,
        "initial_q": INITIAL_Q,
        "gamma": GAMMA,
        "num_runs": NUM_RUNS,
        "num_episodes": NUM_EPISODES,
        "seed": SEED,
    }
    num_methods = 1 + len(set(EPSILON_VALUES)) + len(set(OFF_POLICY_EPSILON_VALUES))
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
            "off_policy_behavior": "Epsilon-greedy from Q at the start of each episode",
            "visit_rule": "Every visit with positive weight, in reverse episode order",
            "episode_zero": "Start value of the initial policy (greedy from initial_q for off-policy MC)",
            "evaluation_tie_rule": "Greedy execution takes the lowest maximizing action",
        },
        project_root=PROJECT_ROOT,
    )
    np.savez_compressed(output / "results.npz", **results)
    _save_comparison(output, results)
    print(output)
    return output


if __name__ == "__main__":
    main()
