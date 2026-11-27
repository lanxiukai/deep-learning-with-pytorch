"""Compare TD(0), n-step TD, forward lambda-returns and online TD(lambda).

All estimators observe the same uniform-policy random walks. Each curve shows
the value RMSE over nonterminal states after each episode, averaged across runs.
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
ALPHA = 0.1
GAMMA = 1.0
SEED = 42
ALGORITHM_ID = 5000
TRACE_DECAY = 0.8  # Shared by the forward lambda-return and the online state trace.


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
    trace_decay,
    max_steps,
):
    """Update all value tables in place from one episode or capped fragment."""
    states, rewards = [mdp.start_state], []
    eligibility = np.zeros_like(online_values)  # Reset traces on each new fragment.
    terminated = False
    for transition in prediction_steps(
        mdp, policy, action_rng, transition_rng, max_steps
    ):
        _, reward, successor, terminated = transition
        td_lambda_step(
            online_values,
            eligibility,
            transition,
            alpha=alpha,
            gamma=gamma,
            trace_decay=trace_decay,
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

    # The forward view fits targets computed from a single frozen value table.
    update_forward_lambda(
        forward_values,
        states,
        rewards,
        alpha=alpha,
        gamma=gamma,
        trace_decay=trace_decay,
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
    trace_decay,
    on_run_complete=None,
):
    """Average the per-run RMSE for each method at each training episode."""
    horizon_labels = {}
    for n in n_steps:
        if not isinstance(n, (int, np.integer)) or n < 1:
            raise ValueError("TD horizons must be positive integers.")
        horizon_labels[n] = "TD(0)" if n == 1 else f"{n}-step TD"
    methods = (*horizon_labels.values(), "Forward λ-return", "Online TD(λ)")
    rmse_sums = {method: np.zeros(num_episodes) for method in methods}
    nonterminal = ~mdp.terminal
    reference = truth[nonterminal]

    for run in range(num_runs):
        action_rng, transition_rng, _ = make_rngs(base_seed, run, algorithm_id)
        values = {method: np.zeros(mdp.num_states) for method in methods}
        n_step_values = {n: values[label] for n, label in horizon_labels.items()}
        for episode in range(num_episodes):
            train_prediction_fragment(
                mdp,
                policy,
                action_rng,
                transition_rng,
                n_step_values,
                values["Forward λ-return"],
                values["Online TD(λ)"],
                alpha=alpha,
                gamma=gamma,
                trace_decay=trace_decay,
                max_steps=max_episode_steps,
            )
            for method, table in values.items():
                error = table[nonterminal] - reference
                rmse_sums[method][episode] += np.sqrt(np.mean(error**2))
        if on_run_complete is not None:
            on_run_complete(1)
    return {method: totals / num_runs for method, totals in rmse_sums.items()}


def main():
    from dl_utils.plot.curves import save_curve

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
            trace_decay=TRACE_DECAY,
            on_run_complete=progress.update,
        )

    reset_dir(OUTPUT_DIR)
    path = OUTPUT_DIR / "metrics.png"
    save_curve(
        range(1, NUM_EPISODES + 1),
        curves,
        path,
        xlabel="Training episode",
        ylabel="Mean value RMSE over nonterminal states",
        title=f"TD prediction on shared random walks (λ = {TRACE_DECAY:g})",
    )
    print(path)
    return OUTPUT_DIR


if __name__ == "__main__":
    main()
