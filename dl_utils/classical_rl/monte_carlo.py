"""Monte Carlo prediction and control on finite tabular tasks."""

import numpy as np

from dl_utils.classical_rl.dynamic_programming import exact_policy_value
from dl_utils.classical_rl.experiment_support import make_rngs
from dl_utils.classical_rl.prediction import (
    empirical_td_fixed_point,
    sample_prediction_fragment,
    td_error,
)
from dl_utils.classical_rl.tabular_updates import (
    discounted_returns,
    epsilon_greedy_probabilities,
    suffix_importance_weights,
    visit_indices,
)


def sample_prediction_episode(mdp, policy, action_rng, transition_rng):
    """Sample a complete episode of a proper fixed policy, including its terminal state."""
    states, rewards, _ = sample_prediction_fragment(
        mdp, policy, action_rng, transition_rng
    )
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
    td_step_size=0.1,
    on_run_complete=None,
):
    """Compare visit-based MC, online TD(0) and the empirical TD fixed point."""
    errors = {name: np.empty((num_runs, num_episodes)) for name in (*methods, "td_0")}
    lengths = np.empty((num_runs, num_episodes), dtype=int)
    returns = np.empty_like(lengths, dtype=float)
    terminal_states = np.empty_like(lengths)
    tables, seeds = {}, []
    for run in range(num_runs):
        action_rng, reward_rng, streams = make_rngs(base_seed, run, algorithm_id)
        seeds.append({"run_index": run, "streams": streams})
        values = {name: np.zeros(mdp.num_states) for name in errors}
        counts = {name: np.zeros(mdp.num_states, dtype=int) for name in methods}
        td_values = values["td_0"]
        transitions = np.zeros((mdp.num_states, mdp.num_states), dtype=int)
        reward_sums = np.zeros(mdp.num_states)
        for episode in range(num_episodes):
            trajectory, rewards = sample_prediction_episode(
                mdp, policy, action_rng, reward_rng
            )
            states = trajectory[:-1]
            targets = discounted_returns(rewards, gamma)
            for state, reward, successor in zip(
                states, rewards, trajectory[1:], strict=True
            ):
                transitions[state, successor] += 1
                reward_sums[state] += reward
                td_values[state] += td_step_size * td_error(
                    td_values, state, reward, successor, mdp.terminal[successor], gamma
                )
            for name, first_visit in methods.items():
                for time in visit_indices(states, first_visit=first_visit):
                    visited = states[time]
                    counts[name][visited] += 1
                    values[name][visited] += (
                        targets[time] - values[name][visited]
                    ) / counts[name][visited]
            for name, estimate in values.items():
                errors[name][run, episode] = np.sqrt(
                    np.mean((estimate[~mdp.terminal] - truth[~mdp.terminal]) ** 2)
                )
            lengths[run, episode] = len(rewards)
            returns[run, episode] = targets[0]
            terminal_states[run, episode] = trajectory[-1]
        for name in methods:
            tables.setdefault(f"{name}_values", []).append(values[name].copy())
            tables.setdefault(f"{name}_counts", []).append(counts[name].copy())
        for name, table in (
            ("online_td_values", td_values),
            (
                "batch_td_values",
                empirical_td_fixed_point(transitions, reward_sums, mdp.terminal, gamma),
            ),
            ("transition_counts", transitions),
            ("reward_sums", reward_sums),
        ):
            tables.setdefault(name, []).append(table)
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
            # This epsilon-soft policy stays fixed until all return updates finish.
            state, terminated = mdp.start_state, False
            pairs, rewards = [], []
            while not terminated:
                action = int(action_rng.choice(mdp.num_actions, p=policy[state]))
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


class _FirstVisitIS:
    """Ordinary and self-normalized IS share a numerator for each table entry."""

    def __init__(self, shape):
        self.counts = np.zeros(shape, dtype=int)
        self.weight_sums = np.zeros(shape)
        self.weighted_returns = np.zeros(shape)

    def add_episode(self, keys, returns, weights):
        for t in visit_indices(keys, first_visit=True):
            key = keys[t]
            self.counts[key] += 1
            self.weight_sums[key] += weights[t]
            self.weighted_returns[key] += weights[t] * returns[t]

    def estimates(self, missing=np.nan):
        return tuple(
            np.divide(
                self.weighted_returns,
                denominator,
                out=np.full_like(self.weighted_returns, missing),
                where=denominator > 0,
            )
            for denominator in (self.counts, self.weight_sums)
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
    on_run_complete=None,
):
    """Estimate the fixed target policy from complete episodes of a covering behavior."""
    if np.any((target_policy[~mdp.terminal] > 0) & (behavior[~mdp.terminal] == 0)):
        raise ValueError(
            "The behavior policy must cover the target's actions at nonterminal states."
        )
    shape = (num_runs, num_episodes)
    errors = {name: np.empty(shape) for name in ("ordinary_is", "weighted_is")}
    coverage, maximum_weights = np.empty(shape), np.empty(shape)
    lengths = np.empty(shape, dtype=int)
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
        state_estimates = _FirstVisitIS(mdp.num_states)
        action_estimates = _FirstVisitIS((mdp.num_states, mdp.num_actions))
        for episode in range(num_episodes):
            state, terminated = mdp.start_state, False
            states, actions, rewards, behavior_probs, target_probs = [], [], [], [], []
            while not terminated:
                action = int(action_rng.choice(mdp.num_actions, p=behavior[state]))
                states.append(state)
                actions.append(action)
                behavior_probs.append(behavior[state, action])
                target_probs.append(target_policy[state, action])
                state, reward, terminated = mdp.sample(state, action, reward_rng)
                rewards.append(reward)
            returns = discounted_returns(rewards, gamma)
            weights = suffix_importance_weights(target_probs, behavior_probs)
            state_estimates.add_episode(states, returns, weights)
            # Conditioning on the first action leaves only the subsequent action ratios.
            action_estimates.add_episode(
                list(zip(states, actions, strict=True)),
                returns,
                suffix_importance_weights(
                    target_probs, behavior_probs, skip_current=True
                ),
            )
            for name, estimate in zip(
                errors, state_estimates.estimates(missing=0.0), strict=True
            ):
                # Score the running predictor with its initial zero at uncovered states.
                errors[name][run, episode] = np.sqrt(
                    np.mean((estimate[~mdp.terminal] - truth[~mdp.terminal]) ** 2)
                )
            coverage[run, episode] = np.mean(
                state_estimates.weight_sums[~mdp.terminal] > 0
            )
            lengths[run, episode] = len(rewards)
            maximum_weights[run, episode] = weights.max()
            for key, items in zip(
                logs,
                (states, actions, rewards, behavior_probs, target_probs),
                strict=True,
            ):
                logs[key].extend(items)
            offsets.append(offsets[-1] + len(rewards))
        for suffix, estimates in (("", state_estimates), ("_q", action_estimates)):
            ordinary, weighted = estimates.estimates()
            ordinary[mdp.terminal] = weighted[mdp.terminal] = 0.0
            for name, table in (
                ("ordinary", ordinary),
                ("weighted", weighted),
                ("counts", estimates.counts),
                ("weight_sums", estimates.weight_sums),
            ):
                tables.setdefault(name + suffix, []).append(table)
        if on_run_complete is not None:
            on_run_complete(1)
    return errors, coverage, lengths, maximum_weights, tables, logs, offsets, seeds
