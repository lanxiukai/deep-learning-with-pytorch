"""One-step tabular temporal-difference control."""

import numpy as np

from dl_utils.classical_rl.experiment_support import make_rngs
from dl_utils.classical_rl.tabular_updates import (
    epsilon_greedy_probabilities,
    q_learning_error,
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
