"""Episodic Monte Carlo control on finite tabular tasks."""

import numpy as np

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

    def __init__(self, policy):
        self.policy = policy
        self.q = np.zeros(policy.shape)
        self.counts = np.zeros(policy.shape, dtype=int)
        self.start_counts = np.zeros_like(self.counts)
        self.returns = []
        self.lengths = []

    def update(self, pairs, rewards, gamma, *, first_visit):
        """Update action values from a complete episode before improving the policy."""
        returns = discounted_returns(rewards, gamma)
        for t in visit_indices(pairs, first_visit=first_visit):
            pair = pairs[t]
            self.counts[pair] += 1
            self.q[pair] += (returns[t] - self.q[pair]) / self.counts[pair]
        self.start_counts[pairs[0]] += 1
        self.returns.append(returns[0])
        self.lengths.append(len(rewards))


def mc_exploring_starts(mdp, num_episodes, gamma, action_rng, transition_rng):
    """Start from a uniform nonterminal pair and average every visit.

    Episodes must terminate almost surely under each policy encountered.
    Greedy ties take the lowest action index.
    """
    policy = np.zeros((mdp.num_states, mdp.num_actions))
    policy[:, 0] = 1.0
    run = ControlRun(policy)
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


def mc_epsilon_greedy(mdp, num_episodes, gamma, action_rng, transition_rng, *, epsilon):
    """Sample from the environment start and average forward first visits to each pair."""
    if not 0 < epsilon < 1:
        raise ValueError("MC epsilon-greedy requires 0 < epsilon < 1.")
    run = ControlRun(np.full((mdp.num_states, mdp.num_actions), 1 / mdp.num_actions))
    for _ in range(num_episodes):
        pairs, rewards, _ = sample_episode(
            mdp, run.policy, mdp.start_state, action_rng, transition_rng
        )
        run.update(pairs, rewards, gamma, first_visit=True)
        run.policy = epsilon_greedy_probabilities(run.q, epsilon)
    return run, epsilon_greedy_probabilities(run.q, 0.0)
