"""Compare exploring starts, epsilon-greedy and off-policy Monte Carlo control.

ES chooses a uniform starting pair. The other methods start in the middle.
Off-policy MC fixes an epsilon-greedy behavior policy for each episode and
learns a greedy target with weighted importance sampling. The panels evaluate
the learned policy and the greedy policy from Q. For off-policy MC they coincide.
"""

from functools import partial

import numpy as np
from numpy.typing import ArrayLike
from tqdm import tqdm

from dl_utils.classical_rl.dynamic_programming import exact_policy_value
from dl_utils.classical_rl.experiment_support import make_rngs
from dl_utils.classical_rl.monte_carlo import (
    mc_epsilon_greedy,
    mc_exploring_starts,
    mc_off_policy_control,
)
from dl_utils.classical_rl.rl_math import initial_policy_table
from dl_utils.classical_rl.tabular import slippery_random_walk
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


def _run_mc_trial(
    train,
    mdp,
    num_episodes,
    gamma,
    actions,
    transitions,
    *,
    initial_q,
    one_hot,
    start_value,
):
    """Evaluate both policies immediately after each episode using the shared value cache."""
    start_counts = np.zeros_like(initial_q, dtype=int)
    returns, lengths = [], []
    policy_values, greedy_values = [], []

    def record_episode(run, pairs, start_return):
        start_counts[pairs[0]] += 1
        returns.append(start_return)
        lengths.append(len(pairs))
        policy_values.append(start_value(run.policy))
        greedy_values.append(start_value(one_hot[run.q.argmax(axis=1)]))

    run, _ = train(
        mdp,
        num_episodes,
        gamma,
        actions,
        transitions,
        initial_q=initial_q,
        on_episode_end=record_episode,
    )
    initial_value = start_value(run.initial_policy)
    return {
        "q": run.q,
        "return_sums": run.return_sums,
        "counts": run.counts,
        "cumulative_weights": run.cumulative_weights,
        "start_counts": start_counts,
        "policies": run.policy,
        "greedy_policies": one_hot[run.q.argmax(axis=1)],
        "training_returns": returns,
        "training_lengths": lengths,
        "policy_start_values": [initial_value, *policy_values],
        "greedy_start_values": [initial_value, *greedy_values],
    }


def compare_mc_control(
    mdp,
    epsilon_values,
    *,
    num_runs,
    num_episodes,
    gamma,
    seed,
    off_policy_epsilon_values=None,
    initial_policy: ArrayLike | None = None,
    initial_q: ArrayLike = 0.0,
    on_run_complete=None,
):
    """Compare exploring starts, epsilon-greedy and off-policy MC on the same MDP.

    By default, both epsilon-greedy behavior sweeps use the same epsilon values.
    Both curves start at each method's initial policy value. Off-policy MC starts
    greedy with respect to initial_q. The other methods start from initial_policy.
    After each episode, evaluate the learned policy and greedy execution from Q.
    Per-run arrays start with method and run axes.

    Call on_run_complete(1), if provided, after each run's evaluation.
    """
    shape = (mdp.num_states, mdp.num_actions)  # (S, A)
    # initial_policy (A,) or (1, A) shared row, (S, A) table, None for uniform
    policy_0 = initial_policy_table(shape, initial_policy)
    q_0 = np.full(shape, initial_q, dtype=float)  # initial_q scalar or (S, A) table
    # Solve each distinct policy once across runs and curves.
    value_cache = {}
    one_hot = np.eye(mdp.num_actions)

    def start_value(policy):
        key = policy.tobytes()
        if key not in value_cache:
            value_cache[key] = exact_policy_value(mdp, policy, gamma)[mdp.start_state]
        return value_cache[key]

    trainers = {
        "MC Exploring Starts": partial(mc_exploring_starts, initial_policy=policy_0)
    }
    epsilon_values = tuple(dict.fromkeys(epsilon_values))
    for epsilon in epsilon_values:
        trainers[f"ε = {epsilon}"] = partial(
            mc_epsilon_greedy, epsilon=epsilon, initial_policy=policy_0
        )
    if off_policy_epsilon_values is None:
        off_policy_epsilon_values = epsilon_values
    for epsilon in dict.fromkeys(off_policy_epsilon_values):
        trainers[f"Off-policy MC (ε = {epsilon})"] = partial(
            mc_off_policy_control, epsilon=epsilon
        )

    # trials list[list[dict]], trials[m] holds the run result dicts for method m
    trials = []
    for train in trainers.values():
        runs = []  # list[dict], runs[r] is the result dict for independent run r
        for index in range(num_runs):
            # Fresh training RNGs with matching seeds across methods at this run index
            actions, transitions, _ = make_rngs(seed, index, 0)
            runs.append(
                _run_mc_trial(
                    train,
                    mdp,
                    num_episodes,
                    gamma,
                    actions,
                    transitions,
                    initial_q=q_0,
                    one_hot=one_hot,
                    start_value=start_value,
                )
            )
            if on_run_complete is not None:
                on_run_complete(1)
        trials.append(runs)
    # M methods, R runs per method, E training episodes
    return {
        "initial_policy": policy_0,
        "initial_q": q_0,
        "methods": np.array(list(trainers)),  # (M,)
        "completed_episodes": np.arange(num_episodes + 1),  # (E + 1,)
        # Stack each field over (method, run), preserving the per-run axes
        # q (M, R, S, A), both start-value curves (M, R, E + 1)
        **{
            field: np.array([[run[field] for run in runs] for runs in trials])
            for field in trials[0][0]  # Keys from the first method's first run
        },
    }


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
