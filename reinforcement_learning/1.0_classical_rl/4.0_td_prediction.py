"""Sweep n for n-step TD and λ for forward λ-returns and online TD(λ).

Every setting observes the same uniform-policy random walks. Each panel shows
one algorithm's nonterminal value RMSE after each episode, averaged across runs.
Online TD at λ=0 matches n=1 step by step. The forward targets bootstrap from
the value estimates at the start of the fragment.
"""

import numpy as np
from tqdm import tqdm

from dl_utils.classical_rl.dynamic_programming import exact_policy_value
from dl_utils.classical_rl.experiment_support import make_rngs
from dl_utils.classical_rl.sampling import prediction_steps
from dl_utils.classical_rl.tabular import random_walk
from dl_utils.classical_rl.temporal_difference import (
    td_lambda_step,
    update_forward_lambda,
    update_n_step_td,
)
from dl_utils.filesystem.directories import reset_dir
from dl_utils.filesystem.project_root import infer_project_root

OUTPUT_DIR = infer_project_root() / "output/rl/classical_rl/td_prediction"
NUM_RUNS = 20
NUM_EPISODES = 300
MAX_EPISODE_STEPS = 120
NUM_NONTERMINAL = 9
N_STEPS = (1, 4, 8)  # n=1 is TD(0).
LAMBDA_VALUES = (0.0, 0.8, 1.0)  # Shared by forward λ-returns and online TD(λ).
ALPHA = 0.1
GAMMA = 1.0
SEED = 42
ALGORITHM_ID = 5000


def train_prediction_fragment(
    mdp,
    policy,
    action_rng,
    transition_rng,
    n_step_values,
    forward_values,
    online_values,
    *,
    alpha,
    gamma,
    max_steps,
):
    """Update the independent tables for all n and λ from one shared fragment."""
    states, rewards = [mdp.start_state], []
    # Each online learner starts the fragment with its own zero eligibility trace.
    traces = {decay: np.zeros_like(values) for decay, values in online_values.items()}
    terminated = False
    for transition in prediction_steps(
        mdp, policy, action_rng, transition_rng, max_steps
    ):
        _, reward, successor, terminated = transition
        for decay, values in online_values.items():
            td_lambda_step(
                values,
                traces[decay],
                transition,
                alpha=alpha,
                gamma=gamma,
                trace_decay=decay,
            )
        states.append(successor)
        rewards.append(reward)
        truncated = not terminated and len(rewards) == max_steps
        for n, values in n_step_values.items():
            update_n_step_td(
                values,
                states,
                rewards,
                n=n,
                alpha=alpha,
                gamma=gamma,
                terminated=terminated,
                truncated=truncated,
            )

    # Each forward learner computes its targets from its own frozen value table.
    for decay, values in forward_values.items():
        update_forward_lambda(
            values,
            states,
            rewards,
            alpha=alpha,
            gamma=gamma,
            trace_decay=decay,
            terminated=terminated,
        )


def run_td_prediction(
    mdp,
    policy,
    truth,
    *,
    base_seed,
    algorithm_id,
    alpha,
    gamma,
    num_runs,
    num_episodes,
    max_episode_steps,
    n_steps,
    lambda_values,
    on_run_complete=None,
):
    """Return mean RMSE curves grouped by algorithm and then by n or λ."""
    n_steps = tuple(n_steps)
    lambda_values = tuple(lambda_values)
    for n in n_steps:
        if not isinstance(n, (int, np.integer)) or n < 1:
            raise ValueError("TD horizons must be positive integers.")
    settings = {
        "n-step TD": n_steps,
        "Forward λ-return": lambda_values,
        "Online TD(λ)": lambda_values,
    }

    def zeros_by_setting(size):
        return {
            method: {parameter: np.zeros(size) for parameter in parameters}
            for method, parameters in settings.items()
        }

    rmse_sums = zeros_by_setting(num_episodes)
    nonterminal = ~mdp.terminal
    reference = truth[nonterminal]

    for run in range(num_runs):
        action_rng, transition_rng, _ = make_rngs(base_seed, run, algorithm_id)
        values = zeros_by_setting(mdp.num_states)
        for episode in range(num_episodes):
            train_prediction_fragment(
                mdp,
                policy,
                action_rng,
                transition_rng,
                values["n-step TD"],
                values["Forward λ-return"],
                values["Online TD(λ)"],
                alpha=alpha,
                gamma=gamma,
                max_steps=max_episode_steps,
            )
            for method, tables in values.items():
                for parameter, table in tables.items():
                    error = table[nonterminal] - reference
                    rmse_sums[method][parameter][episode] += np.sqrt(np.mean(error**2))
        if on_run_complete is not None:
            on_run_complete(1)
    return {
        method: {parameter: total / num_runs for parameter, total in totals.items()}
        for method, totals in rmse_sums.items()
    }


def _save_prediction_plot(path, curves_by_method):
    from dl_utils.plot._backend import pyplot as plt

    figure, axes = plt.subplots(
        1, 3, sharex=True, sharey=True, figsize=(13, 4.5), layout="constrained"
    )
    for axis, (method, curves) in zip(axes, curves_by_method.items(), strict=True):
        symbol = "n" if method == "n-step TD" else "λ"
        for parameter, curve in curves.items():
            axis.plot(
                range(1, len(curve) + 1),
                curve,
                label=f"{symbol} = {parameter:g}",
                marker="o" if len(curve) == 1 else None,
            )
        axis.set_title(method)
        axis.grid(alpha=0.25)
        axis.legend()
    figure.suptitle("TD prediction on shared random walks")
    figure.supxlabel("Training episode")
    figure.supylabel("Mean value RMSE over nonterminal states")
    figure.savefig(path, dpi=160)
    plt.close(figure)


def main():
    mdp = random_walk(NUM_NONTERMINAL)
    policy = np.full((mdp.num_states, mdp.num_actions), 1 / mdp.num_actions)
    truth = exact_policy_value(mdp, policy, GAMMA)
    with tqdm(total=NUM_RUNS, desc="TD prediction", unit="run") as progress:
        curves = run_td_prediction(
            mdp,
            policy,
            truth,
            base_seed=SEED,
            algorithm_id=ALGORITHM_ID,
            alpha=ALPHA,
            gamma=GAMMA,
            num_runs=NUM_RUNS,
            num_episodes=NUM_EPISODES,
            max_episode_steps=MAX_EPISODE_STEPS,
            n_steps=N_STEPS,
            lambda_values=LAMBDA_VALUES,
            on_run_complete=progress.update,
        )

    reset_dir(OUTPUT_DIR)
    path = OUTPUT_DIR / "metrics.png"
    _save_prediction_plot(path, curves)
    print(path)
    return OUTPUT_DIR


if __name__ == "__main__":
    main()
