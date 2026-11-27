"""Episodic Monte Carlo control on finite tabular tasks.

An optional on_episode_end(run, pairs, start_return) observer sees the updated
policy and action values after a complete episode.
"""

import numpy as np
from numpy.typing import ArrayLike

from dl_utils.classical_rl.rl_math import discounted_returns, initial_policy_table
from dl_utils.classical_rl.sampling import sample_episode


class ControlRun:
    """Policy, sample means, and coverage for one independent training run."""

    def __init__(self, policy, initial_q: ArrayLike = 0.0):
        # State-action tables (S, A)
        self.initial_policy = policy.copy()
        self.policy = policy
        self.q = np.full(policy.shape, initial_q, dtype=float)
        # Totals for this run
        # Sum of discounted returns per (s, a) across all episodes
        self.return_sums = np.zeros_like(self.q)
        self.counts = np.zeros(policy.shape, dtype=int)  # Total visits per (s, a)
        self.cumulative_weights = self.counts  # On-policy visits have unit weight.

    def record_visit(self, pair, g):
        self.return_sums[pair] += g
        self.counts[pair] += 1

    def update_episode(self, pairs, rewards, gamma, *, epsilon):
        """Update every visit in reverse and return the discounted episode return."""
        # pairs list of T (s_t, a_t) tuples, T may vary across episodes
        # rewards list[float], length T, shape (T,) as an array
        # rewards[t] = sampled R_{t+1} for the transition (s_t, a_t, s_{t+1})
        g = 0.0  # G_T at the end of the episode
        # Uniform exploration mass per action, including the greedy action
        exploration_per_action = epsilon / self.policy.shape[1]
        for t in reversed(range(len(rewards))):  # t in [T - 1, T - 2, ..., 0]
            pair = pairs[t]  # (s_t, a_t) [indices into (S, A) tables]
            g = gamma * g + rewards[t]  # G_t = R_{t+1} + gamma * G_{t+1}
            # Every visit contributes, including repeated pairs within an episode
            self.record_visit(pair, g)
            self.q[pair] = self.return_sums[pair] / self.counts[pair]

            state, _ = pair
            # Improve self.policy[state] (A,) using the updated self.q[state] (A,)
            greedy_action = self.q[state].argmax()  # First maximizer on a tie.
            # pi(a | s) = epsilon / A + (1 - epsilon) * 1[a == greedy_action]
            self.policy[state].fill(exploration_per_action)
            self.policy[state, greedy_action] += 1.0 - epsilon

        return g


def mc_exploring_starts(
    mdp,
    num_episodes,
    gamma,
    action_rng,
    transition_rng,
    *,
    initial_policy: ArrayLike | None = None,
    initial_q: ArrayLike = 0.0,
    on_episode_end=None,
):
    """Math-RL Algorithm 5.2. Draw a uniform start pair and improve greedily."""
    # policy (S, A), uniform if initial_policy is None
    policy = initial_policy_table((mdp.num_states, mdp.num_actions), initial_policy)
    run = ControlRun(policy, initial_q)  # initial_q broadcast to (S, A)
    nonterminal = np.flatnonzero(~mdp.terminal)  # (S_nonterminal,) [state indices]
    for _ in range(num_episodes):
        # Uniform start pair (s_0, a_0) from nonterminal states and all actions
        state = int(action_rng.choice(nonterminal))
        action = int(action_rng.integers(mdp.num_actions))
        # Force a_0, then follow run.policy until termination
        pairs, rewards, _ = sample_episode(
            mdp, run.policy, state, action_rng, transition_rng, first_action=action
        )
        # T pairs and T rewards, epsilon = 0 for greedy improvement
        start_return = run.update_episode(pairs, rewards, gamma, epsilon=0.0)
        if on_episode_end is not None:
            on_episode_end(run, pairs, start_return)
    return run, run.policy  # (S, A) final policy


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
    on_episode_end=None,
):
    """Math-RL Algorithm 5.3. Sample from the environment start under the current policy.

    The run holds the learned epsilon-greedy policy. Also return its greedy
    counterpart extracted from Q for evaluation.
    """
    # policy (S, A), uniform if initial_policy is None
    policy = initial_policy_table((mdp.num_states, mdp.num_actions), initial_policy)
    run = ControlRun(policy, initial_q)  # initial_q broadcast to (S, A)
    for _ in range(num_episodes):
        # Start at mdp.start_state and use run.policy from the first action
        pairs, rewards, _ = sample_episode(
            mdp, run.policy, mdp.start_state, action_rng, transition_rng
        )
        # T pairs and T rewards, epsilon controls exploration in the updated policy
        start_return = run.update_episode(pairs, rewards, gamma, epsilon=epsilon)
        if on_episode_end is not None:
            on_episode_end(run, pairs, start_return)
    # (S,) greedy action indices select identity rows -> (S, A) one-hot policy
    greedy_policy = np.eye(mdp.num_actions)[run.q.argmax(axis=1)]
    return run, greedy_policy


def mc_off_policy_control(
    mdp,
    num_episodes,
    gamma,
    action_rng,
    transition_rng,
    *,
    epsilon,
    initial_q: ArrayLike = 0.0,
    on_episode_end=None,
):
    """Learn a greedy target from epsilon-greedy behavior, with 0 < epsilon < 1."""
    shape = (mdp.num_states, mdp.num_actions)  # (S, A)
    one_hot = np.eye(mdp.num_actions)  # (A, A) [selected action, action]
    # Broadcast initial_q to (S, A) and select one greedy action per state
    greedy_actions = np.broadcast_to(initial_q, shape).argmax(axis=1)  # (S,)
    run = ControlRun(one_hot[greedy_actions], initial_q)  # target policy (S, A)
    run.cumulative_weights = np.zeros_like(run.q)  # (S, A) [weight sums C(s, a)]

    for _ in range(num_episodes):
        # Behavior (S, A) fixed for the episode, from the current greedy target
        # b(a | s) = (1 - epsilon) * pi(a | s) + epsilon / A
        behavior = (1.0 - epsilon) * run.policy + epsilon / mdp.num_actions
        # T state-action pairs (s_t, a_t) and T sampled rewards R_{t+1}
        pairs, rewards, _ = sample_episode(
            mdp, behavior, mdp.start_state, action_rng, transition_rng
        )
        # List of T sampling probabilities b(a_t | s_t), one per step
        behavior_probs = [behavior[pair] for pair in pairs]
        returns = discounted_returns(rewards, gamma)  # (T,) [G_t per step]
        # W_t covers actions after step t, with an empty suffix at T - 1
        weight = 1.0
        for t in reversed(range(len(pairs))):  # t in [T - 1, T - 2, ..., 0]
            pair = pairs[t]  # (s_t, a_t) [indices into (S, A) tables]
            state, action = pair
            # Weighted mean update, add W_t to C(s_t, a_t) before computing W_t / C
            run.cumulative_weights[pair] += weight
            step_size = weight / run.cumulative_weights[pair]
            run.q[pair] += step_size * (returns[t] - run.q[pair])
            # Greedy target row (A,) from the updated Q row
            greedy = run.q[state].argmax()
            run.policy[state] = one_hot[greedy]
            # Earlier weights include the ratio for a_t under the updated target
            # Mismatch -> zero earlier weights, t = 0 -> end of the sweep
            if action != greedy or t == 0:
                break
            weight /= behavior_probs[t]  # W_{t-1} = W_t / b(a_t | s_t)

        # Unweighted visit statistics over all T steps of the behavior episode
        for pair, g in zip(pairs, returns, strict=True):
            run.record_visit(pair, g)
        if on_episode_end is not None:
            on_episode_end(run, pairs, returns[0])
    return run, run.policy  # (S, A) final greedy target policy
