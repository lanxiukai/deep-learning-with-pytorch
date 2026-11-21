"""Off-policy multistep Q targets and same-data tabular prediction.

Historical formula reference: reading-guide commit
16ff2bc193f898af62d9cc438a9a2a17cc1bb4bc, 7.2e-multistep.md sections 5–6
(retained extension). The a9023af curriculum keeps on-policy multistep methods
and traces as the shared foundation; these off-policy operators remain available
without becoming implementation tasks. Ordinary sampled-bootstrap IS and
expected-residual trace operators are different estimators.
"""

from time import perf_counter

import numpy as np

from dl_utils.classical_rl.experiment_support import make_rngs
from dl_utils.classical_rl.tabular_updates import discounted_target


def _fragment(q, policy, states, actions, rewards):
    q, policy = np.asarray(q, dtype=float), np.asarray(policy, dtype=float)
    states, actions, rewards = (
        np.asarray(states),
        np.asarray(actions),
        np.asarray(rewards, dtype=float),
    )
    return q, policy, states, actions, rewards


def expected_trace_targets(
    q,
    policy,
    states,
    actions,
    rewards,
    *,
    terminated,
    gamma,
    trace_decay,
    kind,
    behavior_probabilities=None,
):
    """Return frozen Expected-Sarsa/Retrace/TB labels, deltas and coefficients.

    c[i] gates propagation of delta[i] to EARLIER starts; the current error
    never receives rho[current]. No action at a terminal successor is queried.
    TB ignores behavior probabilities entirely. A cutoff retains E_pi Q(S_H).
    """
    q, policy, states, actions, rewards = _fragment(q, policy, states, actions, rewards)
    length = len(rewards)
    selected = policy[states[:length], actions[:length]]
    if kind == "retrace":
        behavior = np.asarray(behavior_probabilities, dtype=float)
        coefficients = trace_decay * np.minimum(1, selected / behavior[:length])
    elif kind == "tree_backup":
        coefficients = trace_decay * selected
    else:
        coefficients = np.zeros(length)
    delta = np.empty(length)
    for time in range(length):
        next_value = (
            0.0
            if terminated and time == length - 1
            else float(policy[states[time + 1]] @ q[states[time + 1]])
        )
        delta[time] = (
            rewards[time] + gamma * next_value - q[states[time], actions[time]]
        )
    correction = np.empty(length)
    correction[-1] = delta[-1]
    for time in range(length - 2, -1, -1):
        correction[time] = (
            delta[time] + gamma * coefficients[time + 1] * correction[time + 1]
        )
    targets = q[states[:length], actions[:length]] + correction
    return targets, delta, coefficients


def n_step_is_q_targets(
    q,
    policy,
    states,
    actions,
    rewards,
    behavior_probabilities,
    *,
    terminated,
    gamma,
    n_steps,
):
    """Sampled-bootstrap n-step labels plus the full conditioned-Q IS weights.

    Ratios start at t+1. When the window ends nonterminally, A[end] is sampled
    from behavior and INCLUDED in the product. True termination has no A_T.
    Even fragments shorter than n produce one target for every executed start.
    """
    q, policy, states, actions, rewards = _fragment(q, policy, states, actions, rewards)
    length = len(rewards)
    behavior = np.asarray(behavior_probabilities, dtype=float)
    targets, weights, spans = (
        np.empty(length),
        np.empty(length),
        np.empty(length, dtype=int),
    )
    for time in range(length):
        end = min(time + n_steps, length)
        terminal_end = terminated and end == length
        bootstrap = 0.0 if terminal_end else float(q[states[end], actions[end]])
        targets[time] = discounted_target(
            rewards[time:end], gamma, bootstrap_value=bootstrap
        )
        last_ratio = end - 1 if terminal_end else end
        weight = 1.0
        for index in range(time + 1, last_ratio + 1):
            weight *= policy[states[index], actions[index]] / behavior[index]
        weights[time], spans[time] = weight, end - time
    return targets, weights, spans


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
    on_run_complete=None,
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
        if on_run_complete is not None:
            on_run_complete(1)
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
