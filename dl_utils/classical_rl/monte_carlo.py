"""Episodic Monte Carlo control on finite tabular tasks."""

from functools import partial

import numpy as np
from numpy.typing import ArrayLike

from dl_utils.classical_rl.dynamic_programming import exact_policy_value
from dl_utils.classical_rl.experiment_support import make_rngs
from dl_utils.classical_rl.tabular import initial_policy_table
from dl_utils.classical_rl.tabular_updates import discounted_returns


def sample_episode(
    mdp, policy, state, action_rng, transition_rng, *, first_action=None, max_steps=None
):
    """Follow a fixed policy, optionally prescribing the first action or an evaluation cap."""
    pairs, rewards = [], []
    terminated = False
    while not terminated and (max_steps is None or len(rewards) < max_steps):
        action = (
            first_action
            if not pairs and first_action is not None
            else int(action_rng.choice(mdp.num_actions, p=policy[state]))
        )
        pairs.append((state, action))
        state, reward, terminated = mdp.sample(state, action, transition_rng)
        rewards.append(reward)
    return pairs, rewards, terminated


class ControlRun:
    """Policy, sample means, and coverage for one independent training run."""

    def __init__(self, policy, initial_q: ArrayLike = 0.0):
        self.policy = policy
        self.q = np.full(policy.shape, initial_q, dtype=float)
        self.return_sums = np.zeros_like(self.q)
        self.counts = np.zeros(policy.shape, dtype=int)
        self.start_counts = np.zeros_like(self.counts)
        self.returns = []
        self.lengths = []
        self.greedy_action_history = []  # One entry per completed training episode.

    def update_episode(self, pairs, rewards, gamma, *, epsilon):
        """Average every return in reverse order and improve only the state just visited."""
        g = 0.0
        exploration_per_action = epsilon / self.policy.shape[1]
        for t in reversed(range(len(rewards))):
            pair = pairs[t]
            g = gamma * g + rewards[t]
            self.return_sums[pair] += g
            self.counts[pair] += 1
            self.q[pair] = self.return_sums[pair] / self.counts[pair]

            state, _ = pair
            greedy_action = self.q[state].argmax()  # First maximizer on a tie.
            self.policy[state].fill(exploration_per_action)
            self.policy[state, greedy_action] += 1.0 - epsilon

        self.start_counts[pairs[0]] += 1
        self.returns.append(g)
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
    """Math-RL Algorithm 5.2. Draw a uniform start pair and improve greedily."""
    policy = initial_policy_table((mdp.num_states, mdp.num_actions), initial_policy)
    run = ControlRun(policy, initial_q)
    nonterminal = np.flatnonzero(~mdp.terminal)
    for _ in range(num_episodes):
        state = int(action_rng.choice(nonterminal))
        action = int(action_rng.integers(mdp.num_actions))
        pairs, rewards, _ = sample_episode(
            mdp, run.policy, state, action_rng, transition_rng, first_action=action
        )
        run.update_episode(pairs, rewards, gamma, epsilon=0.0)
    return run, run.policy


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
    """Math-RL Algorithm 5.3. Sample from the environment start under the current policy.

    The run holds the learned epsilon-greedy policy. Also return its greedy
    counterpart extracted from Q for evaluation.
    """
    policy = initial_policy_table((mdp.num_states, mdp.num_actions), initial_policy)
    run = ControlRun(policy, initial_q)
    for _ in range(num_episodes):
        pairs, rewards, _ = sample_episode(
            mdp, run.policy, mdp.start_state, action_rng, transition_rng
        )
        run.update_episode(pairs, rewards, gamma, epsilon=epsilon)
    greedy_policy = np.eye(mdp.num_actions)[run.q.argmax(axis=1)]
    return run, greedy_policy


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
                    "return_sums": run.return_sums,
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
