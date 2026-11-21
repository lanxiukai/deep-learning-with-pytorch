"""Tabular temporal-difference learning with eligibility traces."""

from time import perf_counter

import numpy as np

from dl_utils.classical_rl.dynamic_programming import exact_policy_value
from dl_utils.classical_rl.experiment_support import make_rngs
from dl_utils.classical_rl.tabular_updates import (
    advance_action_trace,
    advance_trace,
    epsilon_greedy_probabilities,
    lambda_returns,
)


def frozen_consistency(
    states, rewards, frozen_values, gamma, trace_decay, *, terminated
):
    """Compare offline total increments without mutating the value snapshot.

    This identity uses accumulating traces. Replacing traces and conventional
    online TD(lambda) are different algorithms and are not claimed equivalent.
    """
    states = np.asarray(states, dtype=int)
    frozen_values = np.asarray(frozen_values, dtype=float)
    targets = lambda_returns(
        rewards, frozen_values[states], gamma, trace_decay, terminated=terminated
    )
    forward = np.zeros_like(frozen_values)
    np.add.at(forward, states[:-1], targets - frozen_values[states[:-1]])
    backward, traces = np.zeros_like(frozen_values), np.zeros_like(frozen_values)
    for time, reward in enumerate(rewards):
        next_value = (
            0.0
            if terminated and time == len(rewards) - 1
            else frozen_values[states[time + 1]]
        )
        delta = reward + gamma * next_value - frozen_values[states[time]]
        advance_trace(
            traces, int(states[time]), gamma, trace_decay, kind="accumulating"
        )
        backward += delta * traces
    return {
        "targets": targets,
        "forward_increment": forward,
        "backward_increment": backward,
        "maximum_absolute_difference": float(np.max(np.abs(forward - backward))),
    }


def run_td_lambda(
    mdp,
    policy,
    truth,
    *,
    base_seed,
    method_ids,
    alpha,
    gamma,
    trace_decay,
    num_runs,
    num_episodes,
    max_episode_steps,
    on_run_complete=None,
):
    """Compare TD(0) and accumulating or replacing state traces."""
    errors, tables, logs, seeds = {}, {}, {}, []
    for method, method_id in method_ids.items():
        trace_kind = "replacing" if method == "replacing" else "accumulating"
        decay = 0.0 if method == "td_0" else trace_decay
        errors[method] = np.empty((num_runs, num_episodes))
        lengths = np.empty_like(errors[method], dtype=int)
        truncated = np.empty_like(lengths, dtype=bool)
        last_states = np.empty_like(lengths)
        for run in range(num_runs):
            action_rng, reward_rng, streams = make_rngs(base_seed, run, method_id)
            seeds.append({"method": method, "run_index": run, "streams": streams})
            values = np.zeros(mdp.num_states)
            counts = np.zeros(mdp.num_states, dtype=int)
            for episode in range(num_episodes):
                state, terminated = mdp.start_state, False
                traces = np.zeros(mdp.num_states)
                episode_length = 0
                for time in range(max_episode_steps):
                    episode_length += 1
                    action = int(action_rng.choice(mdp.num_actions, p=policy[state]))
                    next_state, reward, terminated = mdp.sample(
                        state, action, reward_rng
                    )
                    # Read the entire target from the pre-update table.
                    delta = (
                        reward
                        + gamma * (0.0 if terminated else values[next_state])
                        - values[state]
                    )
                    advance_trace(traces, state, gamma, decay, kind=trace_kind)
                    values += alpha * delta * traces
                    counts[state] += 1
                    state = next_state
                    if terminated:
                        break
                errors[method][run, episode] = np.sqrt(
                    np.mean((values[~mdp.terminal] - truth[~mdp.terminal]) ** 2)
                )
                lengths[run, episode] = episode_length
                truncated[run, episode] = not terminated
                last_states[run, episode] = state
            tables.setdefault(f"{method}_values", []).append(values.copy())
            tables.setdefault(f"{method}_counts", []).append(counts.copy())
            if on_run_complete is not None:
                on_run_complete(1)
        for key, value in (
            ("lengths", lengths),
            ("truncated", truncated),
            ("last_states", last_states),
        ):
            logs[f"{method}_{key}"] = value
    return errors, tables, logs, seeds


def run_sarsa_lambda(
    mdp,
    method,
    bootstrap_kind,
    decay,
    method_id,
    *,
    base_seed,
    alpha,
    epsilon,
    gamma,
    num_runs,
    num_episodes,
    max_episode_steps,
    evaluation_episodes,
    evaluation_max_steps,
    on_run_complete=None,
):
    """Train and evaluate one action-trace method across independent runs."""
    seeds, counters = [], []
    scores = np.empty((num_runs, num_episodes))
    lengths, caps = (
        np.empty_like(scores, dtype=int),
        np.empty_like(scores, dtype=bool),
    )
    eval_scores = np.empty((num_runs, evaluation_episodes))
    eval_lengths, eval_caps = (
        np.empty_like(eval_scores, dtype=int),
        np.empty_like(eval_scores, dtype=bool),
    )
    exact = np.empty((num_runs, 1))
    final_q, final_counts = [], []
    raw = {
        name: []
        for name in (
            "states",
            "actions",
            "rewards",
            "next_states",
            "next_actions",
            "terminated",
            "truncated",
            "behavior_probability",
            "next_behavior_probability",
            "next_action_greedy",
            "delta",
            "trace_l1_before_cut",
            "trace_cut",
        )
    }
    offsets = [0]
    for run in range(num_runs):
        started = perf_counter()
        action_rng, reward_rng, streams = make_rngs(base_seed, run, method_id)
        seeds.append(
            {"method": method, "run": run, "phase": "learning", "streams": streams}
        )
        q = np.zeros((mdp.num_states, mdp.num_actions))
        visits = np.zeros_like(q, dtype=int)
        cuts = 0
        for episode in range(num_episodes):
            state = mdp.start_state
            probabilities = epsilon_greedy_probabilities(q[state], epsilon)
            action = int(action_rng.choice(mdp.num_actions, p=probabilities))
            behavior_probability = probabilities[action]
            traces, total = np.zeros_like(q), 0.0
            step, terminated, truncated = -1, False, False
            for step in range(max_episode_steps):
                next_state, reward, terminated = mdp.sample(state, action, reward_rng)
                if terminated:
                    next_action, next_probability, greedy_next = -1, 0.0, True
                    target = reward
                else:
                    probabilities = epsilon_greedy_probabilities(q[next_state], epsilon)
                    next_action = int(
                        action_rng.choice(mdp.num_actions, p=probabilities)
                    )
                    next_probability = probabilities[next_action]
                    greedy_next = bool(
                        q[next_state, next_action] == q[next_state].max()
                    )
                    bootstrap = (
                        q[next_state, next_action]
                        if bootstrap_kind == "sampled"
                        else q[next_state].max()
                    )
                    target = reward + gamma * bootstrap
                delta = target - q[state, action]
                advance_action_trace(traces, state, action, gamma, decay)
                q += alpha * delta * traces
                visits[state, action] += 1
                trace_size = float(np.abs(traces).sum())
                cut = bootstrap_kind == "maximum" and decay > 0 and not greedy_next
                if cut:
                    traces.fill(0.0)
                    cuts += 1
                truncated = step + 1 == max_episode_steps and not terminated
                for name, item in zip(
                    raw,
                    (
                        state,
                        action,
                        reward,
                        next_state,
                        next_action,
                        terminated,
                        truncated,
                        behavior_probability,
                        next_probability,
                        greedy_next,
                        delta,
                        trace_size,
                        cut,
                    ),
                ):
                    raw[name].append(item)
                total += reward
                if terminated or truncated:
                    break
                state, action, behavior_probability = (
                    next_state,
                    next_action,
                    next_probability,
                )
            scores[run, episode], lengths[run, episode], caps[run, episode] = (
                total,
                step + 1,
                truncated,
            )
            offsets.append(len(raw["actions"]))
        frozen_policy = epsilon_greedy_probabilities(q, 0.0)
        exact[run, 0] = exact_policy_value(mdp, frozen_policy, gamma)[mdp.start_state]
        eval_action_rng, eval_reward_rng, streams = make_rngs(
            base_seed, run, method_id + 10000
        )
        seeds.append(
            {
                "method": method,
                "run": run,
                "phase": "frozen_evaluation",
                "streams": streams,
            }
        )
        for episode in range(evaluation_episodes):
            state, total = mdp.start_state, 0.0
            step, terminated = -1, False
            for step in range(evaluation_max_steps):
                action = int(
                    eval_action_rng.choice(mdp.num_actions, p=frozen_policy[state])
                )
                state, reward, terminated = mdp.sample(state, action, eval_reward_rng)
                total += reward
                if terminated:
                    break
            (
                eval_scores[run, episode],
                eval_lengths[run, episode],
                eval_caps[run, episode],
            ) = total, step + 1, not terminated
        final_q.append(q.copy())
        final_counts.append(visits.copy())
        counters.append(
            {
                "method": method,
                "run": run,
                "environment_steps": int(lengths[run].sum()),
                "table_updates": int(visits.sum()),
                "trace_cuts": cuts,
                "evaluation_steps": int(eval_lengths[run].sum()),
                "seconds": perf_counter() - started,
            }
        )
        if on_run_complete is not None:
            on_run_complete(1)
    tables = {"q": np.asarray(final_q), "counts": np.asarray(final_counts)}
    episodes = {
        "lengths": lengths,
        "truncated": caps,
        "evaluation_returns": eval_scores,
        "evaluation_lengths": eval_lengths,
        "evaluation_truncated": eval_caps,
    }
    trajectories = {
        "offsets": np.asarray(offsets),
        **{key: np.asarray(value) for key, value in raw.items()},
    }
    return (
        scores,
        eval_scores.mean(axis=1)[:, None],
        exact,
        tables,
        episodes,
        trajectories,
        seeds,
        counters,
    )
