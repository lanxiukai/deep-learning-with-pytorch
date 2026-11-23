"""Episodic Monte Carlo control on finite tabular tasks."""

from functools import partial

import numpy as np

from dl_utils.classical_rl.dynamic_programming import exact_policy_value
from dl_utils.classical_rl.experiment_support import make_rngs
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
        self.greedy_action_history = [self.q.argmax(axis=1)]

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
        self.greedy_action_history.append(self.q.argmax(axis=1))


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


def _evaluate_greedy(mdp, run, gamma, num_episodes, action_rng, transition_rng):
    """Score each distinct greedy policy once and sample the final policy independently."""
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
        "greedy_start_values": values[episode_policy],
        "greedy_policies": final_policy,
        "evaluation_returns": sampled_returns,
        "evaluation_lengths": lengths,
    }


def compare_mc_control(
    mdp, epsilon_values, *, num_runs, num_episodes, gamma, seed, evaluation_episodes
):
    """Compare one ES baseline with fixed-start epsilon-greedy runs on the same MDP.

    Episodes must terminate under the training and evaluation policies.
    Per-run arrays start with method and run axes. Greedy start values include
    episode zero. Evaluation takes the lowest-index greedy action on ties.
    """
    epsilons = tuple(epsilon_values)
    if any(not 0 < epsilon < 1 for epsilon in epsilons):
        raise ValueError(
            "Choose epsilon values in (0, 1). Exploring Starts runs separately."
        )
    if len(set(epsilons)) != len(epsilons):
        raise ValueError("Each epsilon value must be distinct.")
    if num_runs < 1 or num_episodes < 1 or evaluation_episodes < 1:
        raise ValueError("Run and episode budgets must be positive.")

    trainers = {"MC Exploring Starts": mc_exploring_starts}
    for epsilon in epsilons:
        trainers[f"ε = {epsilon}"] = partial(mc_epsilon_greedy, epsilon=epsilon)

    trials = []
    for train in trainers.values():
        runs = []
        for index in range(num_runs):
            # Recreate paired streams for each method, independent of sweep order.
            actions, transitions, _ = make_rngs(seed, index, 0)
            run, _ = train(mdp, num_episodes, gamma, actions, transitions)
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
                    ),
                }
            )
        trials.append(runs)
    return {
        "methods": np.array(list(trainers)),
        "completed_episodes": np.arange(num_episodes + 1),
        **{
            field: np.array([[run[field] for run in runs] for runs in trials])
            for field in trials[0][0]
        },
    }
