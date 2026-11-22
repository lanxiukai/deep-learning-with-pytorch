"""On-policy n-step TD prediction and Sarsa control."""

import numpy as np

from dl_utils.classical_rl.eligibility_traces import update_td_lambda_episode
from dl_utils.classical_rl.experiment_support import make_rngs
from dl_utils.classical_rl.prediction import sample_prediction_fragment
from dl_utils.classical_rl.tabular_updates import (
    discounted_returns,
    discounted_target,
    epsilon_greedy_probabilities,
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
    trace_methods,
    on_run_complete=None,
):
    """Sample each fixed-policy fragment once and apply every learner to that fragment."""
    horizons = {f"n_{n}": n for n in n_steps}
    methods = [*horizons, *trace_methods]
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
                    kind, decay = trace_methods[name]
                    update_td_lambda_episode(
                        values,
                        counts,
                        states,
                        rewards,
                        terminated,
                        kind=kind,
                        decay=decay,
                        alpha=alpha,
                        gamma=gamma,
                    )
                errors[name][run, episode] = np.sqrt(
                    np.mean((values[~mdp.terminal] - truth[~mdp.terminal]) ** 2)
                )
        if on_run_complete is not None:
            on_run_complete(1)
    return errors, tables, logs, seeds


def run_n_step_sarsa(
    mdp,
    *,
    base_seed,
    algorithm_id_base,
    alpha,
    epsilon,
    gamma,
    num_runs,
    num_episodes,
    max_episode_steps,
    n_steps,
    evaluation_episodes,
    evaluation_max_steps,
    on_run_complete=None,
):
    """Train and evaluate n-step Sarsa on a discrete task."""
    returns, interactions, evaluation, logs, tables, seeds = {}, {}, {}, {}, {}, []
    for n in n_steps:
        label = f"n_{n}"
        returns[label] = np.empty((num_runs, num_episodes))
        lengths = np.empty_like(returns[label], dtype=int)
        updates = np.empty_like(lengths)
        truncated = np.empty_like(lengths, dtype=bool)
        last_states = np.empty_like(lengths)
        eval_scores = np.empty((num_runs, evaluation_episodes))
        eval_truncated = np.empty_like(eval_scores, dtype=bool)
        for run in range(num_runs):
            action_rng, reward_rng, streams = make_rngs(
                base_seed, run, algorithm_id_base + n
            )
            seeds.append(
                {"n": n, "run_index": run, "phase": "training", "streams": streams}
            )
            q = np.zeros((mdp.num_states, mdp.num_actions))
            counts = np.zeros_like(q, dtype=int)
            for episode in range(num_episodes):
                state, score, terminated, update_count = mdp.start_state, 0.0, False, 0
                action = int(
                    action_rng.choice(
                        mdp.num_actions,
                        p=epsilon_greedy_probabilities(q[state], epsilon),
                    )
                )
                states, actions, rewards = [state], [action], []
                length = 0
                for time in range(max_episode_steps):
                    next_state, reward, terminated = mdp.sample(
                        state, action, reward_rng
                    )
                    score += reward
                    # Sample A[t+1] before any pending Q update, then carry it.
                    next_action = (
                        0
                        if terminated
                        else int(
                            action_rng.choice(
                                mdp.num_actions,
                                p=epsilon_greedy_probabilities(q[next_state], epsilon),
                            )
                        )
                    )
                    states.append(next_state)
                    rewards.append(reward)
                    if not terminated:
                        actions.append(next_action)
                    length = len(rewards)
                    boundary = 0.0 if terminated else float(q[next_state, next_action])
                    if length >= n:
                        tau = length - n
                        target = discounted_target(
                            rewards[tau:length], gamma, bootstrap_value=boundary
                        )
                        pair = states[tau], actions[tau]
                        q[pair] += alpha * (target - q[pair])
                        counts[pair] += 1
                        update_count += 1
                    if terminated or length == max_episode_steps:
                        for tau in range(max(0, length - n + 1), length):
                            target = discounted_target(
                                rewards[tau:length], gamma, bootstrap_value=boundary
                            )
                            pair = states[tau], actions[tau]
                            q[pair] += alpha * (target - q[pair])
                            counts[pair] += 1
                            update_count += 1
                        break
                    state, action = next_state, next_action
                returns[label][run, episode] = score
                lengths[run, episode] = length
                updates[run, episode] = update_count
                truncated[run, episode] = not terminated
                last_states[run, episode] = states[-1]
            frozen = epsilon_greedy_probabilities(q, 0.0)
            for key, value in (("q", q), ("counts", counts), ("greedy_policy", frozen)):
                tables.setdefault(f"{label}_{key}", []).append(value.copy())
            eval_actions, eval_rewards, streams = make_rngs(
                base_seed, run, algorithm_id_base + n + 10000
            )
            seeds.append(
                {
                    "n": n,
                    "run_index": run,
                    "phase": "frozen_evaluation",
                    "streams": streams,
                }
            )
            for episode in range(evaluation_episodes):
                state, score, terminated = mdp.start_state, 0.0, False
                for time in range(evaluation_max_steps):
                    action = int(eval_actions.choice(mdp.num_actions, p=frozen[state]))
                    state, reward, terminated = mdp.sample(state, action, eval_rewards)
                    score += reward
                    if terminated:
                        break
                eval_scores[run, episode] = score
                eval_truncated[run, episode] = not terminated
            if on_run_complete is not None:
                on_run_complete(1)
        interactions[label] = lengths.cumsum(axis=1)
        evaluation[label] = eval_scores.mean(axis=1)[:, None]
        for key, value in (
            ("lengths", lengths),
            ("updates", updates),
            ("truncated", truncated),
            ("last_states", last_states),
            ("evaluation_returns", eval_scores),
            ("evaluation_truncated", eval_truncated),
        ):
            logs[f"{label}_{key}"] = value
    return returns, interactions, evaluation, logs, tables, seeds
