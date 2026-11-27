"""One-step tabular temporal-difference prediction and control."""

from functools import partial

import numpy as np

from dl_utils.classical_rl.experiment_support import make_rngs
from dl_utils.classical_rl.prediction import prediction_steps, td_error
from dl_utils.classical_rl.q_learning import train_q_learning_episode
from dl_utils.classical_rl.sarsa import train_sarsa_episode
from dl_utils.classical_rl.tabular_updates import epsilon_greedy_probabilities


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
    trainers = {
        "sarsa": train_sarsa_episode,
        "expected_sarsa": partial(train_sarsa_episode, expected=True),
        "q_learning": train_q_learning_episode,
    }
    unsupported = method_ids.keys() - trainers.keys()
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
        train_episode = trainers[method]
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
                score, episode_length, state, terminated = train_episode(
                    mdp,
                    q,
                    counts,
                    action_rng,
                    reward_rng,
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
