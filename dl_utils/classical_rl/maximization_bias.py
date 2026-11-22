"""Maximization bias in Q-learning and Double Q-learning."""

import numpy as np

from dl_utils.classical_rl.experiment_support import make_rngs
from dl_utils.classical_rl.tabular_updates import (
    epsilon_greedy_probabilities,
    q_learning_error,
    random_argmax,
)


def run_maximization_bias(
    *,
    base_seed,
    method_ids,
    alpha,
    epsilon,
    num_runs,
    num_episodes,
    evaluation_episodes,
    num_noisy_actions,
    noisy_mean,
    noisy_std,
    on_run_complete=None,
):
    """Compare Q-learning targets on the two-stage noisy-reward task."""
    choices = {name: np.empty((num_runs, num_episodes)) for name in method_ids}
    estimates = {name: np.empty((num_runs, num_episodes)) for name in method_ids}
    train_rewards = {name: np.empty((num_runs, num_episodes)) for name in method_ids}
    evaluation = {
        name: np.empty((num_runs, evaluation_episodes)) for name in method_ids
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
            q_a = np.zeros((2, num_noisy_actions))
            q_b = np.zeros_like(q_a)
            for episode in range(num_episodes):
                state, terminated, score = 0, False, 0.0
                while not terminated:
                    num_actions = 2 if state == 0 else num_noisy_actions
                    values = (
                        q_a[state, :num_actions] + q_b[state, :num_actions]
                        if method == "double_q"
                        else q_a[state, :num_actions]
                    )
                    action = int(
                        action_rng.choice(
                            num_actions, p=epsilon_greedy_probabilities(values, epsilon)
                        )
                    )
                    if state == 0:
                        choices[method][run, episode] = action == 0
                        transition = (1, 0.0, False) if action == 0 else (2, 0.0, True)
                    else:
                        transition = (
                            2,
                            float(reward_rng.normal(noisy_mean, noisy_std)),
                            True,
                        )
                    next_state, reward, terminated = transition
                    if method == "q_learning":
                        pair = (state, action)
                        q_a[pair] += alpha * q_learning_error(
                            q_a, pair, transition, gamma=1.0
                        )
                    else:
                        update, other = (
                            (q_a, q_b) if action_rng.random() < 0.5 else (q_b, q_a)
                        )
                        selected = (
                            0
                            if terminated
                            else random_argmax(update[next_state], action_rng)
                        )
                        target = reward + (
                            0.0 if terminated else other[next_state, selected]
                        )
                        update[state, action] += alpha * (
                            target - update[state, action]
                        )
                    score += reward
                    state = next_state
                train_rewards[method][run, episode] = score
                estimates[method][run, episode] = (
                    (q_a[0, 0] + q_b[0, 0]) / 2 if method == "double_q" else q_a[0, 0]
                )
            frozen_values = (q_a + q_b) / 2 if method == "double_q" else q_a
            frozen_a = epsilon_greedy_probabilities(frozen_values[0, :2], 0.0)
            tables.setdefault(f"{method}_q_a", []).append(q_a.copy())
            tables.setdefault(f"{method}_q_b", []).append(q_b.copy())
            tables.setdefault(f"{method}_exact_frozen_value", []).append(
                float(frozen_a[0] * noisy_mean)
            )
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
                action = int(eval_actions.choice(2, p=frozen_a))
                if action == 0:
                    # B's greedy action has the same reward law for every arm.
                    eval_actions.choice(
                        num_noisy_actions,
                        p=epsilon_greedy_probabilities(frozen_values[1], 0.0),
                    )
                    evaluation[method][run, episode] = eval_rewards.normal(
                        noisy_mean, noisy_std
                    )
                else:
                    evaluation[method][run, episode] = 0.0
            if on_run_complete is not None:
                on_run_complete(1)
    return choices, estimates, train_rewards, evaluation, tables, seeds
