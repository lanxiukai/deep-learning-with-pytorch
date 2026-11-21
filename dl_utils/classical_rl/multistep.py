"""Multistep prediction, control, and off-policy tabular experiments."""

from time import perf_counter

import numpy as np

from dl_utils.classical_rl.off_policy import expected_trace_targets, n_step_is_q_targets
from dl_utils.classical_rl.policies import epsilon_greedy_probabilities
from dl_utils.classical_rl.randomness import make_rngs
from dl_utils.classical_rl.returns import discounted_target


def run_n_step_td(
    mdp,
    policy,
    truth,
    *,
    base_seed,
    algorithm_id_base,
    alpha,
    gamma,
    num_runs,
    num_episodes,
    max_episode_steps,
    n_steps,
):
    """Estimate a fixed policy with different n-step backups."""
    errors, logs, tables, seeds = {}, {}, {}, []
    for n in n_steps:
        label = f"n_{n}"
        errors[label] = np.empty((num_runs, num_episodes))
        lengths = np.empty_like(errors[label], dtype=int)
        updates = np.empty_like(lengths)
        truncated = np.empty_like(lengths, dtype=bool)
        last_states = np.empty_like(lengths)
        for run in range(num_runs):
            action_rng, reward_rng, streams = make_rngs(
                base_seed, run, algorithm_id_base + n
            )
            seeds.append({"n": n, "run_index": run, "streams": streams})
            values = np.zeros(mdp.num_states)
            counts = np.zeros(mdp.num_states, dtype=int)
            for episode in range(num_episodes):
                state, terminated, update_count = mdp.start_state, False, 0
                states, rewards = [state], []
                length = 0
                for time in range(max_episode_steps):
                    action = int(action_rng.choice(mdp.num_actions, p=policy[state]))
                    next_state, reward, terminated = mdp.sample(
                        state, action, reward_rng
                    )
                    states.append(next_state)
                    rewards.append(reward)
                    length = len(rewards)
                    boundary = 0.0 if terminated else float(values[next_state])
                    if length >= n:
                        tau = length - n
                        target = discounted_target(
                            rewards[tau:length], gamma, bootstrap_value=boundary
                        )
                        values[states[tau]] += alpha * (target - values[states[tau]])
                        counts[states[tau]] += 1
                        update_count += 1
                    if terminated or length == max_episode_steps:
                        # This also runs when length < n: no start is dropped.
                        for tau in range(max(0, length - n + 1), length):
                            target = discounted_target(
                                rewards[tau:length], gamma, bootstrap_value=boundary
                            )
                            values[states[tau]] += alpha * (
                                target - values[states[tau]]
                            )
                            counts[states[tau]] += 1
                            update_count += 1
                        break
                    state = next_state
                errors[label][run, episode] = np.sqrt(
                    np.mean((values[~mdp.terminal] - truth[~mdp.terminal]) ** 2)
                )
                lengths[run, episode] = length
                updates[run, episode] = update_count
                truncated[run, episode] = not terminated
                last_states[run, episode] = states[-1]
            tables.setdefault(f"{label}_values", []).append(values.copy())
            tables.setdefault(f"{label}_counts", []).append(counts.copy())
        for key, value in (
            ("lengths", lengths),
            ("updates", updates),
            ("truncated", truncated),
            ("last_states", last_states),
        ):
            logs[f"{label}_{key}"] = value
    return errors, logs, tables, seeds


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


def run_off_policy_multistep(
    mdp,
    behavior,
    target_policy,
    truth_q,
    *,
    base_seed,
    algorithm_id,
    alpha,
    gamma,
    trace_decay,
    num_runs,
    num_episodes,
    max_fragment_steps,
    methods,
    n_steps,
    evaluation_episodes,
    evaluation_max_steps,
):
    """Apply multistep targets to shared off-policy fragments."""
    errors = {name: np.empty((num_runs, num_episodes + 1)) for name in methods}
    q_histories = {
        name: np.zeros((num_runs, num_episodes + 1, mdp.num_states, mdp.num_actions))
        for name in methods
    }
    counts = {
        name: np.zeros((num_runs, mdp.num_states, mdp.num_actions), dtype=int)
        for name in methods
    }
    labels = {name: [] for name in methods}
    coefficients = {name: [] for name in methods}
    raw = {
        name: []
        for name in (
            "states",
            "actions",
            "behavior_probabilities",
            "rewards",
            "terminated",
            "truncated",
            "run_index",
            "length",
        )
    }
    state_offsets, reward_offsets = [0], [0]
    eval_returns = np.empty((num_runs, evaluation_episodes))
    eval_lengths, eval_caps = (
        np.empty_like(eval_returns, dtype=int),
        np.empty_like(eval_returns, dtype=bool),
    )
    seeds, counters = [], []
    for run in range(num_runs):
        started = perf_counter()
        action_rng, reward_rng, streams = make_rngs(base_seed, run, algorithm_id)
        seeds.append({"run": run, "phase": "shared_behavior", "streams": streams})
        tables = {name: np.zeros_like(truth_q) for name in methods}
        run_steps, capped_fragments, max_weight = 0, 0, 0.0
        for name in methods:
            errors[name][run, 0] = np.sqrt(np.mean(truth_q[~mdp.terminal] ** 2))
        for episode in range(num_episodes):
            state = mdp.start_state
            states, actions, rewards, probabilities = [state], [], [], []
            terminated = False
            for _ in range(max_fragment_steps):
                action = int(action_rng.choice(mdp.num_actions, p=behavior[state]))
                actions.append(action)
                probabilities.append(float(behavior[state, action]))
                next_state, reward, terminated = mdp.sample(state, action, reward_rng)
                states.append(next_state)
                rewards.append(reward)
                state = next_state
                if terminated:
                    break
            # Extra action is sampled but not executed; ordinary IS needs its density.
            if terminated:
                actions.append(-1)
                probabilities.append(0.0)
            else:
                action = int(action_rng.choice(mdp.num_actions, p=behavior[state]))
                actions.append(action)
                probabilities.append(float(behavior[state, action]))
            states, actions = (
                np.asarray(states, dtype=int),
                np.asarray(actions, dtype=int),
            )
            rewards, probabilities = np.asarray(rewards), np.asarray(probabilities)
            length = len(rewards)
            run_steps += length
            capped_fragments += int(not terminated)
            for method in methods:
                snapshot = tables[method].copy()
                if method == "n_step_is":
                    targets, weights, _ = n_step_is_q_targets(
                        snapshot,
                        target_policy,
                        states,
                        actions,
                        rewards,
                        probabilities,
                        terminated=terminated,
                        gamma=gamma,
                        n_steps=n_steps,
                    )
                    max_weight = max(max_weight, float(weights.max()))
                    diagnostic_coefficients = weights
                else:
                    targets, _, diagnostic_coefficients = expected_trace_targets(
                        snapshot,
                        target_policy,
                        states,
                        actions,
                        rewards,
                        terminated=terminated,
                        gamma=gamma,
                        trace_decay=trace_decay,
                        kind="expected" if method == "expected_sarsa" else method,
                        behavior_probabilities=probabilities
                        if method == "retrace"
                        else None,
                    )
                    weights = np.ones(length)
                # Repeated pairs may update sequentially, but target labels stay frozen.
                for start in range(length):
                    pair = states[start], actions[start]
                    tables[method][pair] += (
                        alpha * weights[start] * (targets[start] - tables[method][pair])
                    )
                    counts[method][run][pair] += 1
                labels[method].extend(targets)
                coefficients[method].extend(diagnostic_coefficients)
                q_histories[method][run, episode + 1] = tables[method]
                errors[method][run, episode + 1] = np.sqrt(
                    np.mean(
                        (tables[method][~mdp.terminal] - truth_q[~mdp.terminal]) ** 2
                    )
                )
            raw["states"].extend(states)
            raw["actions"].extend(actions)
            raw["behavior_probabilities"].extend(probabilities)
            raw["rewards"].extend(rewards)
            for name, item in (
                ("terminated", terminated),
                ("truncated", not terminated),
                ("run_index", run),
                ("length", length),
            ):
                raw[name].append(item)
            state_offsets.append(len(raw["states"]))
            reward_offsets.append(len(raw["rewards"]))
        eval_action_rng, eval_reward_rng, streams = make_rngs(
            base_seed, run, algorithm_id + 10000
        )
        seeds.append(
            {"run": run, "phase": "independent_fixed_target", "streams": streams}
        )
        for episode in range(evaluation_episodes):
            state, total = mdp.start_state, 0.0
            step, terminated = -1, False
            for step in range(evaluation_max_steps):
                action = int(
                    eval_action_rng.choice(mdp.num_actions, p=target_policy[state])
                )
                state, reward, terminated = mdp.sample(state, action, eval_reward_rng)
                total += gamma**step * reward
                if terminated:
                    break
            (
                eval_returns[run, episode],
                eval_lengths[run, episode],
                eval_caps[run, episode],
            ) = total, step + 1, not terminated
        counters.append(
            {
                "run": run,
                "unique_behavior_transitions": run_steps,
                "table_updates_per_predictor": {
                    method: int(counts[method][run].sum()) for method in methods
                },
                "capped_fragments": capped_fragments,
                "maximum_unclipped_is_weight": max_weight,
                "fixed_target_evaluation_steps": int(eval_lengths[run].sum()),
                "seconds": perf_counter() - started,
            }
        )
    return (
        errors,
        q_histories,
        counts,
        labels,
        coefficients,
        raw,
        state_offsets,
        reward_offsets,
        eval_returns,
        eval_lengths,
        eval_caps,
        seeds,
        counters,
    )
