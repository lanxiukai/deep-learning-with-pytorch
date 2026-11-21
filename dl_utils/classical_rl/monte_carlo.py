"""Monte Carlo prediction and control on finite tabular tasks."""

import numpy as np

from dl_utils.classical_rl.dynamic_programming import exact_policy_value
from dl_utils.classical_rl.experiment_support import make_rngs
from dl_utils.classical_rl.tabular_updates import (
    discounted_returns,
    epsilon_greedy_probabilities,
    suffix_importance_weights,
    visit_indices,
)


def sample_prediction_episode(mdp, policy, action_rng, transition_rng):
    """Sample a complete episode of a proper fixed policy, including its terminal state."""
    states, rewards = [mdp.start_state], []
    while True:
        state = states[-1]
        action = int(action_rng.choice(mdp.num_actions, p=policy[state]))
        successor, reward, terminated = mdp.sample(state, action, transition_rng)
        states.append(successor)
        rewards.append(reward)
        if terminated:
            return states, rewards


def run_mc_prediction(
    mdp,
    policy,
    truth,
    methods,
    *,
    base_seed,
    algorithm_id,
    gamma,
    num_runs,
    num_episodes,
    on_run_complete=None,
):
    """Estimate a fixed policy by first-visit and every-visit Monte Carlo."""
    errors = {name: np.empty((num_runs, num_episodes)) for name in methods}
    lengths = np.empty((num_runs, num_episodes), dtype=int)
    returns = np.empty_like(lengths, dtype=float)
    terminal_states = np.empty_like(lengths)
    tables, seeds = {}, []
    for run in range(num_runs):
        action_rng, reward_rng, streams = make_rngs(base_seed, run, algorithm_id)
        seeds.append({"run_index": run, "streams": streams})
        values = {name: np.zeros(mdp.num_states) for name in methods}
        counts = {name: np.zeros(mdp.num_states, dtype=int) for name in methods}
        for episode in range(num_episodes):
            trajectory, rewards = sample_prediction_episode(
                mdp, policy, action_rng, reward_rng
            )
            states = trajectory[:-1]
            targets = discounted_returns(rewards, gamma)
            for name, first_visit in methods.items():
                for time in visit_indices(states, first_visit=first_visit):
                    visited = states[time]
                    counts[name][visited] += 1
                    values[name][visited] += (
                        targets[time] - values[name][visited]
                    ) / counts[name][visited]
                errors[name][run, episode] = np.sqrt(
                    np.mean((values[name][~mdp.terminal] - truth[~mdp.terminal]) ** 2)
                )
            lengths[run, episode] = len(rewards)
            returns[run, episode] = targets[0]
            terminal_states[run, episode] = trajectory[-1]
        for name in methods:
            tables.setdefault(f"{name}_values", []).append(values[name].copy())
            tables.setdefault(f"{name}_counts", []).append(counts[name].copy())
        if on_run_complete is not None:
            on_run_complete(1)
    return errors, lengths, returns, terminal_states, tables, seeds


def run_mc_control(
    mdp,
    *,
    base_seed,
    algorithm_id,
    gamma,
    epsilon,
    num_runs,
    num_episodes,
    evaluation_episodes,
    evaluation_max_steps,
    on_run_complete=None,
):
    """Fit an epsilon-greedy policy and evaluate the frozen result."""
    training_returns = np.empty((num_runs, num_episodes))
    lengths = np.empty_like(training_returns, dtype=int)
    evaluation = np.empty((num_runs, evaluation_episodes))
    evaluation_truncated = np.zeros_like(evaluation, dtype=bool)
    evaluation_lengths = np.empty_like(evaluation, dtype=int)
    final_q, final_counts, final_policies, exact_scores, seeds = [], [], [], [], []
    for run in range(num_runs):
        action_rng, reward_rng, streams = make_rngs(base_seed, run, algorithm_id)
        seeds.append({"run_index": run, "phase": "training", "streams": streams})
        q = np.zeros((mdp.num_states, mdp.num_actions))
        counts = np.zeros_like(q, dtype=int)
        policy = epsilon_greedy_probabilities(q, epsilon)
        for episode in range(num_episodes):
            # Freeze this epsilon-soft behavior until the episode truly ends.
            episode_policy = policy.copy()
            state, terminated = mdp.start_state, False
            pairs, rewards = [], []
            while not terminated:
                action = int(
                    action_rng.choice(mdp.num_actions, p=episode_policy[state])
                )
                pairs.append((state, action))
                state, reward, terminated = mdp.sample(state, action, reward_rng)
                rewards.append(reward)
            targets = discounted_returns(rewards, gamma)
            for time in visit_indices(pairs, first_visit=True):
                pair = pairs[time]
                counts[pair] += 1
                q[pair] += (targets[time] - q[pair]) / counts[pair]
            # Improve only after completing all return updates.
            policy = epsilon_greedy_probabilities(q, epsilon)
            training_returns[run, episode] = targets[0]
            lengths[run, episode] = len(rewards)
        frozen_policy = epsilon_greedy_probabilities(q, 0.0)
        exact_scores.append(
            exact_policy_value(mdp, frozen_policy, gamma)[mdp.start_state]
        )
        final_q.append(q.copy())
        final_counts.append(counts.copy())
        final_policies.append(frozen_policy.copy())
        eval_actions, eval_rewards, streams = make_rngs(
            base_seed, run, algorithm_id + 10000
        )
        seeds.append(
            {"run_index": run, "phase": "frozen_evaluation", "streams": streams}
        )
        for episode in range(evaluation_episodes):
            state, score, terminated = mdp.start_state, 0.0, False
            episode_length = 0
            for time in range(evaluation_max_steps):
                episode_length += 1
                action = int(
                    eval_actions.choice(mdp.num_actions, p=frozen_policy[state])
                )
                state, reward, terminated = mdp.sample(state, action, eval_rewards)
                score += gamma**time * reward
                if terminated:
                    break
            evaluation[run, episode] = score
            evaluation_lengths[run, episode] = episode_length
            evaluation_truncated[run, episode] = not terminated
        if on_run_complete is not None:
            on_run_complete(1)
    return (
        training_returns,
        lengths,
        evaluation,
        evaluation_truncated,
        evaluation_lengths,
        exact_scores,
        final_q,
        final_counts,
        final_policies,
        seeds,
    )


def run_off_policy_mc(
    mdp,
    behavior,
    target_policy,
    truth,
    *,
    base_seed,
    algorithm_id,
    gamma,
    num_runs,
    num_episodes,
    evaluation_episodes,
    evaluation_max_steps,
    on_run_complete=None,
):
    """Estimate an off-policy value using ordinary and weighted returns."""
    errors = {
        name: np.empty((num_runs, num_episodes))
        for name in ("ordinary_is", "weighted_is")
    }
    coverage = np.empty((num_runs, num_episodes))
    lengths = np.empty_like(coverage, dtype=int)
    maximum_weights = np.empty_like(coverage)
    evaluation = np.empty((num_runs, evaluation_episodes))
    eval_truncated = np.zeros_like(evaluation, dtype=bool)
    tables, seeds = {}, []
    logs = {
        key: []
        for key in (
            "states",
            "actions",
            "rewards",
            "behavior_probabilities",
            "target_probabilities",
        )
    }
    offsets = [0]
    for run in range(num_runs):
        action_rng, reward_rng, streams = make_rngs(base_seed, run, algorithm_id)
        seeds.append({"run_index": run, "phase": "behavior", "streams": streams})
        ordinary, weighted = np.zeros(mdp.num_states), np.zeros(mdp.num_states)
        counts = np.zeros(mdp.num_states, dtype=int)
        weight_sums = np.zeros(mdp.num_states)
        q = np.zeros((mdp.num_states, mdp.num_actions))
        control_weights = np.zeros_like(q)
        for episode in range(num_episodes):
            state, terminated = mdp.start_state, False
            states, actions, rewards, behavior_probs, target_probs = [], [], [], [], []
            while not terminated:
                action = int(action_rng.choice(mdp.num_actions, p=behavior[state]))
                states.append(state)
                actions.append(action)
                # Save probabilities actually used when collecting this action.
                behavior_probs.append(float(behavior[state, action]))
                target_probs.append(float(target_policy[state, action]))
                state, reward, terminated = mdp.sample(state, action, reward_rng)
                rewards.append(reward)
            targets = discounted_returns(rewards, gamma)
            weights = suffix_importance_weights(target_probs, behavior_probs)
            for time in visit_indices(states, first_visit=True):
                visited, weight = states[time], weights[time]
                counts[visited] += 1  # Zero-weight episodes still enter ordinary IS.
                ordinary[visited] += (
                    weight * targets[time] - ordinary[visited]
                ) / counts[visited]
                weight_sums[visited] += weight
                if weight_sums[visited] > 0:
                    weighted[visited] += (
                        weight
                        / weight_sums[visited]
                        * (targets[time] - weighted[visited])
                    )
            # Weighted Q control: current action is already conditioned upon.
            # Incorporate its ratio only after updating this pair and improving.
            total_return, weight = 0.0, 1.0
            for time in range(len(rewards) - 1, -1, -1):
                total_return = rewards[time] + gamma * total_return
                pair = states[time], actions[time]
                control_weights[pair] += weight
                q[pair] += weight / control_weights[pair] * (total_return - q[pair])
                greedy_action = int(np.argmax(q[states[time]]))
                if actions[time] != greedy_action:
                    break
                weight /= behavior_probs[time]
            for name, values in (("ordinary_is", ordinary), ("weighted_is", weighted)):
                errors[name][run, episode] = np.sqrt(
                    np.mean((values[~mdp.terminal] - truth[~mdp.terminal]) ** 2)
                )
            coverage[run, episode] = np.mean(weight_sums[~mdp.terminal] > 0)
            lengths[run, episode] = len(rewards)
            maximum_weights[run, episode] = weights.max()
            for key, items in zip(
                logs, (states, actions, rewards, behavior_probs, target_probs)
            ):
                logs[key].extend(items)
            offsets.append(offsets[-1] + len(rewards))
        for name, values in (
            ("ordinary", ordinary),
            ("weighted", weighted),
            ("counts", counts),
            ("weight_sums", weight_sums),
            ("control_q", q),
            ("control_weight_sums", control_weights),
        ):
            tables.setdefault(name, []).append(values.copy())
        frozen = np.eye(mdp.num_actions)[q.argmax(axis=1)]
        tables.setdefault("frozen_control_policy", []).append(frozen)
        tables.setdefault("exact_control_start_value", []).append(
            exact_policy_value(mdp, frozen, gamma)[mdp.start_state]
        )
        eval_actions, eval_rewards, streams = make_rngs(
            base_seed, run, algorithm_id + 10000
        )
        seeds.append(
            {"run_index": run, "phase": "frozen_evaluation", "streams": streams}
        )
        for episode in range(evaluation_episodes):
            state, score, terminated = mdp.start_state, 0.0, False
            for time in range(evaluation_max_steps):
                action = int(eval_actions.choice(mdp.num_actions, p=frozen[state]))
                state, reward, terminated = mdp.sample(state, action, eval_rewards)
                score += gamma**time * reward
                if terminated:
                    break
            evaluation[run, episode] = score
            eval_truncated[run, episode] = not terminated
        if on_run_complete is not None:
            on_run_complete(1)
    return (
        errors,
        coverage,
        lengths,
        maximum_weights,
        evaluation,
        eval_truncated,
        tables,
        logs,
        offsets,
        seeds,
    )
