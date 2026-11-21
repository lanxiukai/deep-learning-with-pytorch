"""One-step tabular temporal-difference prediction and control."""

import numpy as np

from dl_utils.classical_rl.policies import epsilon_greedy_probabilities, random_argmax
from dl_utils.classical_rl.randomness import make_rngs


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
            state, score, terminated = mdp.start_state, 0.0, False
            episode_length = 0
            for time in range(max_episode_steps):
                episode_length += 1
                action = int(action_rng.choice(mdp.num_actions, p=policy[state]))
                next_state, reward, terminated = mdp.sample(state, action, reward_rng)
                # Compute both terms from the old table, including self-loops.
                target = reward + gamma * (0.0 if terminated else values[next_state])
                delta = target - values[state]
                values[state] += alpha * delta
                visits[state] += 1
                score += gamma**time * reward
                state = next_state
                if terminated:
                    break
            errors[run, episode] = np.sqrt(
                np.mean((values[~mdp.terminal] - truth[~mdp.terminal]) ** 2)
            )
            lengths[run, episode] = episode_length
            observed_returns[run, episode] = score
            truncated[run, episode] = not terminated
            last_states[run, episode] = state
        final_values.append(values.copy())
        final_visits.append(visits.copy())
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
):
    """Run the one-step control methods with matched environment budgets."""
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
            q_a = np.zeros((mdp.num_states, mdp.num_actions))
            q_b = np.zeros_like(q_a)
            counts = np.zeros_like(q_a, dtype=int)
            for episode in range(num_episodes):
                state, score, terminated = mdp.start_state, 0.0, False
                # Sarsa must carry the action sampled before its preceding update.
                action = (
                    int(
                        action_rng.choice(
                            mdp.num_actions,
                            p=epsilon_greedy_probabilities(q_a[state], epsilon),
                        )
                    )
                    if method == "sarsa"
                    else 0
                )
                action_to_carry = action
                episode_length = 0
                for time in range(max_episode_steps):
                    episode_length += 1
                    if method != "sarsa":
                        behavior_values = (
                            q_a[state] + q_b[state]
                            if method == "double_q"
                            else q_a[state]
                        )
                        action = int(
                            action_rng.choice(
                                mdp.num_actions,
                                p=epsilon_greedy_probabilities(
                                    behavior_values, epsilon
                                ),
                            )
                        )
                    next_state, reward, terminated = mdp.sample(
                        state, action, reward_rng
                    )
                    if method == "sarsa":
                        next_action = (
                            0
                            if terminated
                            else int(
                                action_rng.choice(
                                    mdp.num_actions,
                                    p=epsilon_greedy_probabilities(
                                        q_a[next_state], epsilon
                                    ),
                                )
                            )
                        )
                        target = reward + gamma * (
                            0.0 if terminated else q_a[next_state, next_action]
                        )
                        q_a[state, action] += alpha * (target - q_a[state, action])
                        action_to_carry = next_action
                    elif method == "expected_sarsa":
                        probabilities = epsilon_greedy_probabilities(
                            q_a[next_state], epsilon
                        )
                        target = reward + gamma * (
                            0.0 if terminated else probabilities @ q_a[next_state]
                        )
                        q_a[state, action] += alpha * (target - q_a[state, action])
                    elif method == "q_learning":
                        target = reward + gamma * (
                            0.0 if terminated else q_a[next_state].max()
                        )
                        q_a[state, action] += alpha * (target - q_a[state, action])
                    else:
                        # Select with the table being updated, evaluate with the
                        # other unchanged table. The coin is independent of reward.
                        update, other = (
                            (q_a, q_b) if action_rng.random() < 0.5 else (q_b, q_a)
                        )
                        next_action = (
                            0
                            if terminated
                            else random_argmax(update[next_state], action_rng)
                        )
                        target = reward + gamma * (
                            0.0 if terminated else other[next_state, next_action]
                        )
                        update[state, action] += alpha * (
                            target - update[state, action]
                        )
                    counts[state, action] += 1
                    score += reward
                    state = next_state
                    if method == "sarsa":
                        action = action_to_carry
                    if terminated:
                        break
                returns[method][run, episode] = score
                lengths[method][run, episode] = episode_length
                truncations[method][run, episode] = not terminated
                last_states[method][run, episode] = state
            behavior_values = q_a + q_b if method == "double_q" else q_a
            frozen = epsilon_greedy_probabilities(behavior_values, 0.0)
            for key, value in (
                ("q_a", q_a),
                ("q_b", q_b),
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
                        next_state, reward, terminated = (
                            (1, 0.0, False) if action == 0 else (2, 0.0, True)
                        )
                    else:
                        next_state, reward, terminated = (
                            2,
                            float(reward_rng.normal(noisy_mean, noisy_std)),
                            True,
                        )
                    if method == "q_learning":
                        target = reward + (0.0 if terminated else q_a[next_state].max())
                        q_a[state, action] += alpha * (target - q_a[state, action])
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
    return choices, estimates, train_rewards, evaluation, tables, seeds
