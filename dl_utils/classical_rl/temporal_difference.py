"""One-step tabular temporal-difference prediction and control."""

import numpy as np

from dl_utils.classical_rl.experiment_support import make_rngs
from dl_utils.classical_rl.prediction import prediction_steps, td_error
from dl_utils.classical_rl.tabular_updates import (
    epsilon_greedy_probabilities,
    q_learning_error,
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
    on_run_complete=None,
):
    """Estimate a fixed policy with one-step semi-gradient updates."""
    errors = np.empty((num_runs, num_episodes))
    lengths = np.empty_like(errors, dtype=int)
    truncated = np.empty_like(errors, dtype=bool)
    last_states = np.empty_like(lengths)
    observed_returns = np.empty_like(errors)
    final_values, final_visits, seeds = [], [], []
    for run in range(num_runs):
        action_rng, reward_rng, streams = make_rngs(base_seed, run, algorithm_id)
        seeds.append({"run_index": run, "streams": streams})
        values = np.zeros(mdp.num_states)
        visits = np.zeros(mdp.num_states, dtype=int)
        for episode in range(num_episodes):
            last_state, score, terminated = mdp.start_state, 0.0, False
            episode_length = 0
            fragment = prediction_steps(
                mdp, policy, action_rng, reward_rng, max_episode_steps
            )
            for time, (state, reward, next_state, terminated) in enumerate(fragment):
                episode_length += 1
                delta = td_error(values, state, reward, next_state, terminated, gamma)
                values[state] += alpha * delta
                visits[state] += 1
                score += gamma**time * reward
                last_state = next_state
            errors[run, episode] = np.sqrt(
                np.mean((values[~mdp.terminal] - truth[~mdp.terminal]) ** 2)
            )
            lengths[run, episode] = episode_length
            observed_returns[run, episode] = score
            truncated[run, episode] = not terminated
            last_states[run, episode] = last_state
        final_values.append(values.copy())
        final_visits.append(visits.copy())
        if on_run_complete is not None:
            on_run_complete(1)
    return (
        errors,
        lengths,
        truncated,
        last_states,
        observed_returns,
        final_values,
        final_visits,
        seeds,
    )


def sarsa_target(reward, gamma, next_values, next_action):
    """Bootstrap from the next action sampled by the behavior policy."""
    return reward + gamma * next_values[next_action]


def expected_sarsa_target(reward, gamma, next_values, epsilon):
    """Average the successor action values under the epsilon-greedy policy."""
    probabilities = epsilon_greedy_probabilities(next_values, epsilon)
    return reward + gamma * (probabilities @ next_values)


def _sample_action(values, epsilon, rng):
    probabilities = epsilon_greedy_probabilities(values, epsilon)
    return int(rng.choice(len(values), p=probabilities))


def _train_control_episode(
    mdp,
    q,
    counts,
    action_rng,
    transition_rng,
    *,
    method,
    alpha,
    epsilon,
    gamma,
    max_episode_steps,
):
    """Update one Q table after each real transition, including the step at a cutoff."""
    state, action = mdp.start_state, None
    score, length, terminated = 0.0, 0, False
    for length in range(1, max_episode_steps + 1):
        if action is None:
            action = _sample_action(q[state], epsilon, action_rng)
        pair = (state, action)
        transition = mdp.sample(state, action, transition_rng)
        successor, reward, terminated = transition
        next_action = None
        if terminated:
            delta = reward - q[pair]
        elif method == "sarsa":
            next_action = _sample_action(q[successor], epsilon, action_rng)
            delta = sarsa_target(reward, gamma, q[successor], next_action) - q[pair]
        elif method == "expected_sarsa":
            delta = (
                expected_sarsa_target(reward, gamma, q[successor], epsilon) - q[pair]
            )
        else:  # Q-learning bootstraps from the maximum in the same table.
            delta = q_learning_error(q, pair, transition, gamma)
        q[pair] += alpha * delta
        counts[pair] += 1
        score += reward
        # Sarsa carries its sampled bootstrap action into the next interaction.
        state, action = successor, next_action
        if terminated:
            break
    return score, length, state, terminated


def run_tabular_control(
    mdp,
    *,
    base_seed,
    method_ids,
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
    """Run the one-step control methods with matched environment budgets."""
    unsupported = method_ids.keys() - {"sarsa", "expected_sarsa", "q_learning"}
    if unsupported:
        raise ValueError(
            f"Unsupported tabular control methods: {', '.join(sorted(unsupported))}"
        )
    returns = {name: np.empty((num_runs, num_episodes)) for name in method_ids}
    lengths = {
        name: np.empty((num_runs, num_episodes), dtype=int) for name in method_ids
    }
    truncations = {
        name: np.zeros((num_runs, num_episodes), dtype=bool) for name in method_ids
    }
    last_states = {
        name: np.empty((num_runs, num_episodes), dtype=int) for name in method_ids
    }
    evaluation = {
        name: np.empty((num_runs, evaluation_episodes)) for name in method_ids
    }
    eval_truncated = {
        name: np.empty((num_runs, evaluation_episodes), dtype=bool)
        for name in method_ids
    }
    tables, seeds = {}, []
    for method, method_id in method_ids.items():
        for run in range(num_runs):
            action_rng, reward_rng, streams = make_rngs(base_seed, run, method_id)
            seeds.append(
                {
                    "method": method,
                    "run_index": run,
                    "phase": "training",
                    "streams": streams,
                }
            )
            q = np.zeros((mdp.num_states, mdp.num_actions))
            counts = np.zeros_like(q, dtype=int)
            for episode in range(num_episodes):
                score, episode_length, state, terminated = _train_control_episode(
                    mdp,
                    q,
                    counts,
                    action_rng,
                    reward_rng,
                    method=method,
                    alpha=alpha,
                    epsilon=epsilon,
                    gamma=gamma,
                    max_episode_steps=max_episode_steps,
                )
                returns[method][run, episode] = score
                lengths[method][run, episode] = episode_length
                truncations[method][run, episode] = not terminated
                last_states[method][run, episode] = state
            frozen = epsilon_greedy_probabilities(q, 0.0)
            for key, value in (
                ("q_a", q),
                ("counts", counts),
                ("greedy_policy", frozen),
            ):
                tables.setdefault(f"{method}_{key}", []).append(value.copy())
            eval_actions, eval_rewards, streams = make_rngs(
                base_seed, run, method_id + 10000
            )
            seeds.append(
                {
                    "method": method,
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
                evaluation[method][run, episode] = score
                eval_truncated[method][run, episode] = not terminated
            if on_run_complete is not None:
                on_run_complete(1)
    return (
        returns,
        lengths,
        truncations,
        last_states,
        evaluation,
        eval_truncated,
        tables,
        seeds,
    )
