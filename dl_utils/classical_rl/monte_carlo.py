"""Episodic Monte Carlo control on finite tabular tasks."""

from functools import partial

import numpy as np
from numpy.typing import ArrayLike

from dl_utils.classical_rl.dynamic_programming import exact_policy_value
from dl_utils.classical_rl.experiment_support import make_rngs
from dl_utils.classical_rl.tabular import initial_policy_table
from dl_utils.classical_rl.tabular_updates import (
    discounted_returns,
    epsilon_greedy_probabilities,
    visit_indices,
)


def sample_episode(
    mdp, policy, state, action_rng, transition_rng, *, first_action=None, max_steps=None
):
    """Follow a fixed policy, optionally prescribing the first action or an evaluation cap."""
    pairs, rewards = [], []
    terminated = False
    while max_steps is None or len(rewards) < max_steps:
        action = (
            int(action_rng.choice(mdp.num_actions, p=policy[state]))
            if first_action is None
            else first_action
        )
        first_action = None
        pairs.append((state, action))
        state, reward, terminated = mdp.sample(state, action, transition_rng)
        rewards.append(reward)
        if terminated:
            break
    return pairs, rewards, terminated


class ControlRun:
    """Policy, sample means, and coverage for one independent training run."""

    def __init__(self, policy, initial_q: ArrayLike = 0.0):
        self.policy = policy
        self.q = np.full(policy.shape, initial_q, dtype=float)
        self.counts = np.zeros(policy.shape, dtype=int)
        self.start_counts = np.zeros_like(self.counts)
        self.returns = []
        self.lengths = []
        self.greedy_action_history = []  # One entry per completed training episode.

    def update(self, pairs, rewards, gamma, *, first_visit):
        """Update action values from a complete episode before improving the policy."""
        returns = discounted_returns(rewards, gamma)
        for t in visit_indices(pairs, first_visit=first_visit):
            pair = pairs[t]
            self.counts[pair] += 1
            if self.counts[pair] == 1:
                self.q[pair] = returns[t]
            else:
                self.q[pair] += (returns[t] - self.q[pair]) / self.counts[pair]
        self.start_counts[pairs[0]] += 1
        self.returns.append(returns[0])
        self.lengths.append(len(rewards))
        self.greedy_action_history.append(self.q.argmax(axis=1))


def mc_exploring_starts(
    mdp,
    num_episodes,
    gamma,
    action_rng,
    transition_rng,
    *,
    initial_policy: ArrayLike | None = None,
    initial_q: ArrayLike = 0.0,
):
    """Start from a uniform nonterminal pair and average every visit.

    After the forced first move, follow the current policy to termination.
    Improve only visited states, taking the lowest action index on greedy ties.
    """
    policy = initial_policy_table((mdp.num_states, mdp.num_actions), initial_policy)
    run = ControlRun(policy, initial_q)
    nonterminal = np.flatnonzero(~mdp.terminal)
    for _ in range(num_episodes):
        state = int(action_rng.choice(nonterminal))
        action = int(action_rng.integers(mdp.num_actions))
        pairs, rewards, _ = sample_episode(
            mdp, policy, state, action_rng, transition_rng, first_action=action
        )
        run.update(pairs, rewards, gamma, first_visit=False)
        for visited in {s for s, _ in pairs}:
            policy[visited] = 0.0
            policy[visited, run.q[visited].argmax()] = 1.0
    return run, policy


def mc_epsilon_greedy(
    mdp,
    num_episodes,
    gamma,
    action_rng,
    transition_rng,
    *,
    epsilon,
    initial_policy: ArrayLike | None = None,
    initial_q: ArrayLike = 0.0,
):
    """Use first visits from the environment start and improve after each full episode.

    The supplied initial policy governs every action in the first episode.
    """
    policy = initial_policy_table((mdp.num_states, mdp.num_actions), initial_policy)
    run = ControlRun(policy, initial_q)
    for _ in range(num_episodes):
        pairs, rewards, _ = sample_episode(
            mdp, run.policy, mdp.start_state, action_rng, transition_rng
        )
        run.update(pairs, rewards, gamma, first_visit=True)
        run.policy = epsilon_greedy_probabilities(run.q, epsilon)
    return run, epsilon_greedy_probabilities(run.q, 0.0)


def _evaluate_greedy(
    mdp, run, gamma, num_episodes, action_rng, transition_rng, initial_start_value
):
    """Follow the initial policy's score with the greedy scores from completed episodes."""
    unique_actions, episode_policy = np.unique(
        run.greedy_action_history, axis=0, return_inverse=True
    )
    one_hot = np.eye(mdp.num_actions)
    values = np.array(
        [
            exact_policy_value(mdp, one_hot[actions], gamma)[mdp.start_state]
            for actions in unique_actions
        ]
    )
    final_policy = one_hot[run.greedy_action_history[-1]]
    sampled_returns = np.empty(num_episodes)
    lengths = np.empty(num_episodes, dtype=int)
    for episode in range(num_episodes):
        _, rewards, _ = sample_episode(
            mdp, final_policy, mdp.start_state, action_rng, transition_rng
        )
        sampled_returns[episode] = discounted_returns(rewards, gamma)[0]
        lengths[episode] = len(rewards)
    return {
        "greedy_start_values": np.concatenate(
            ([initial_start_value], values[episode_policy])
        ),
        "greedy_policies": final_policy,
        "evaluation_returns": sampled_returns,
        "evaluation_lengths": lengths,
    }


def compare_mc_control(
    mdp,
    epsilon_values,
    *,
    num_runs,
    num_episodes,
    gamma,
    seed,
    evaluation_episodes,
    initial_policy: ArrayLike | None = None,
    initial_q: ArrayLike = 0.0,
):
    """Compare one ES baseline with fixed-start epsilon-greedy runs on the same MDP.

    Episodes must terminate under the training and evaluation policies.
    All runs start with the same policy, action values, and zero visit counts.
    At episode zero, evaluate the supplied policy. After each episode, evaluate
    the greedy policy with lowest-index tie breaking. Per-run arrays start with
    method and run axes.
    """
    shape = (mdp.num_states, mdp.num_actions)
    policy_0 = initial_policy_table(shape, initial_policy)
    q_0 = np.full(shape, initial_q, dtype=float)
    initial_start_value = exact_policy_value(mdp, policy_0, gamma)[mdp.start_state]
    trainers = {"MC Exploring Starts": mc_exploring_starts}
    for epsilon in epsilon_values:
        trainers[f"ε = {epsilon}"] = partial(mc_epsilon_greedy, epsilon=epsilon)

    trials = []
    for train in trainers.values():
        runs = []
        for index in range(num_runs):
            # Recreate paired streams for each method, independent of sweep order.
            actions, transitions, _ = make_rngs(seed, index, 0)
            run, _ = train(
                mdp,
                num_episodes,
                gamma,
                actions,
                transitions,
                initial_policy=policy_0,
                initial_q=q_0,
            )
            eval_actions, eval_transitions, _ = make_rngs(seed, index, 1)
            runs.append(
                {
                    "q": run.q,
                    "counts": run.counts,
                    "start_counts": run.start_counts,
                    "policies": run.policy,
                    "training_returns": run.returns,
                    "training_lengths": run.lengths,
                    **_evaluate_greedy(
                        mdp,
                        run,
                        gamma,
                        evaluation_episodes,
                        eval_actions,
                        eval_transitions,
                        initial_start_value,
                    ),
                }
            )
        trials.append(runs)
    return {
        "initial_policy": policy_0,
        "initial_q": q_0,
        "methods": np.array(list(trainers)),
        "completed_episodes": np.arange(num_episodes + 1),
        **{
            field: np.array([[run[field] for run in runs] for runs in trials])
            for field in trials[0][0]
        },
    }
