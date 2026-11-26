"""On-policy n-step TD prediction and forward lambda-return prediction."""

import numpy as np

from dl_utils.classical_rl.experiment_support import make_rngs
from dl_utils.classical_rl.prediction import sample_prediction_fragment, td_error
from dl_utils.classical_rl.tabular_updates import (
    discounted_returns,
    discounted_target,
    lambda_returns,
)


def update_n_step_episode(
    values, counts, states, rewards, terminated, *, n, alpha, gamma
):
    """Replay each n-step update when its last reward becomes available."""
    tail_start = max(0, len(rewards) - n)
    for t in range(tail_start):
        state = states[t]
        target = discounted_target(
            rewards[t : t + n], gamma, bootstrap_value=values[states[t + n]]
        )
        values[state] += alpha * (target - values[state])
        counts[state] += 1
    # All remaining starts end at the same terminal or pre-reset cutoff state.
    # Freeze its value before updating any of these starts, even for self-loops.
    boundary = 0.0 if terminated else values[states[-1]]
    tail_targets = discounted_returns(rewards[tail_start:], gamma, tail_value=boundary)
    for state, target in zip(states[tail_start:-1], tail_targets, strict=True):
        values[state] += alpha * (target - values[state])
        counts[state] += 1


def run_multistep_prediction(
    mdp,
    policy,
    truth,
    *,
    base_seed,
    stream_id,
    alpha,
    gamma,
    num_runs,
    num_episodes,
    max_episode_steps,
    n_steps,
    trace_decay,
    on_run_complete=None,
):
    """Sample each fixed-policy fragment once and apply every learner to that fragment."""
    horizons = {f"n_{n}": n for n in n_steps}
    methods = [*horizons, "lambda_return"]
    shape = (num_runs, num_episodes)
    errors = {name: np.empty(shape) for name in methods}
    logs = {
        "lengths": np.empty(shape, dtype=int),
        "truncated": np.empty(shape, dtype=bool),
        "last_states": np.empty(shape, dtype=int),
    }
    tables, seeds = {}, []
    for name in methods:
        tables[f"{name}_values"] = np.zeros((num_runs, mdp.num_states))
        tables[f"{name}_counts"] = np.zeros((num_runs, mdp.num_states), dtype=int)
    for run in range(num_runs):
        action_rng, transition_rng, streams = make_rngs(base_seed, run, stream_id)
        seeds.append({"run_index": run, "streams": streams})
        for episode in range(num_episodes):
            states, rewards, terminated = sample_prediction_fragment(
                mdp, policy, action_rng, transition_rng, max_episode_steps
            )
            logs["lengths"][run, episode] = len(rewards)
            logs["truncated"][run, episode] = not terminated
            logs["last_states"][run, episode] = states[-1]
            for name in methods:
                values = tables[f"{name}_values"][run]
                counts = tables[f"{name}_counts"][run]
                if name in horizons:
                    update_n_step_episode(
                        values,
                        counts,
                        states,
                        rewards,
                        terminated,
                        n=horizons[name],
                        alpha=alpha,
                        gamma=gamma,
                    )
                else:
                    targets = lambda_returns(
                        rewards,
                        values[states],
                        gamma,
                        trace_decay,
                        terminated=terminated,
                    )
                    for state, target in zip(states[:-1], targets, strict=True):
                        values[state] += alpha * (target - values[state])
                        counts[state] += 1
                errors[name][run, episode] = np.sqrt(
                    np.mean((values[~mdp.terminal] - truth[~mdp.terminal]) ** 2)
                )
        if on_run_complete is not None:
            on_run_complete(1)
    return errors, tables, logs, seeds


def frozen_consistency(
    states, rewards, frozen_values, gamma, trace_decay, *, terminated
):
    """Compare frozen forward returns with discounted TD residual sums."""
    states = np.asarray(states, dtype=int)
    frozen_values = np.asarray(frozen_values, dtype=float)
    targets = lambda_returns(
        rewards, frozen_values[states], gamma, trace_decay, terminated=terminated
    )
    deltas = np.empty(len(rewards))
    for t, reward in enumerate(rewards):
        deltas[t] = td_error(
            frozen_values,
            states[t],
            reward,
            states[t + 1],
            terminated and t == len(rewards) - 1,
            gamma,
        )
    value_differences = targets - frozen_values[states[:-1]]
    residual_sums = discounted_returns(deltas, gamma * trace_decay)
    return {
        "targets": targets,
        "lambda_return_minus_value": value_differences,
        "weighted_td_residual_sums": residual_sums,
        "maximum_per_visit_error": float(
            np.max(np.abs(value_differences - residual_sums), initial=0.0)
        ),
    }
