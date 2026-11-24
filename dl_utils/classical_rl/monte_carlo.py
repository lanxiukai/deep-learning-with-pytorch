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
    # policy (S, A) [state, action], policy[state] (A,)
    pairs, rewards = [], []
    terminated = False
    while not terminated and (max_steps is None or len(rewards) < max_steps):
        action = (
            first_action
            if not pairs and first_action is not None
            else int(action_rng.choice(mdp.num_actions, p=policy[state]))
        )
        pairs.append((state, action))  # (s_t, a_t)
        # mdp.P (S, A, S) -> mdp.P[state, action] (S,) [next state]
        state, reward, terminated = mdp.sample(state, action, transition_rng)
        rewards.append(reward)  # R_{t+1}
    # T sampled steps -> T pairs (2,) and T scalar rewards
    return pairs, rewards, terminated


class ControlRun:
    """Policy, sample means, and coverage for one independent training run."""

    def __init__(self, policy, initial_q: ArrayLike = 0.0):
        # State-action tables (S, A)
        self.policy = policy
        self.q = np.full(policy.shape, initial_q, dtype=float)
        # Totals for this run
        # Sum of discounted returns per (s, a) across all episodes
        self.return_sums = np.zeros_like(self.q)
        self.counts = np.zeros(policy.shape, dtype=int)  # Total visits per (s, a)
        self.start_counts = np.zeros_like(self.counts)  # Episodes starting with (s, a)
        # History lists indexed by completed episode in this run
        self.returns = []  # list[float], discounted return G_0 per episode
        self.lengths = []  # list[int], number of steps per episode
        self.greedy_action_history = []  # list of (S,) arrays of greedy action indices

    def update_episode(self, pairs, rewards, gamma, *, epsilon):
        """Update Q and policy from one episode, processing every visit in reverse."""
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
            self.return_sums[pair] += g
            self.counts[pair] += 1
            self.q[pair] = self.return_sums[pair] / self.counts[pair]

            state, _ = pair
            # Improve self.policy[state] (A,) using the updated self.q[state] (A,)
            greedy_action = self.q[state].argmax()  # First maximizer on a tie.
            # pi(a | s) = epsilon / A + (1 - epsilon) * 1[a == greedy_action]
            self.policy[state].fill(exploration_per_action)
            self.policy[state, greedy_action] += 1.0 - epsilon

        self.start_counts[pairs[0]] += 1  # First pair (s_0, a_0), once per episode
        self.returns.append(g)  # G_0 after the reverse sweep
        self.lengths.append(len(rewards))  # Episode length
        self.greedy_action_history.append(self.q.argmax(axis=1))  # (S,) for evaluation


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
        run.update_episode(pairs, rewards, gamma, epsilon=0.0)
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
        run.update_episode(pairs, rewards, gamma, epsilon=epsilon)
    # (S,) greedy action indices select identity rows -> (S, A) one-hot policy
    greedy_policy = np.eye(mdp.num_actions)[run.q.argmax(axis=1)]
    return run, greedy_policy


def _evaluate_greedy(
    mdp, run, gamma, num_episodes, action_rng, transition_rng, initial_start_value
):
    """Follow the initial policy's score with the greedy scores from completed episodes."""
    # E completed training episodes, U distinct greedy policies
    # (E, S) history -> unique_actions (U, S), episode_policy (E,) [unique row index]
    unique_actions, episode_policy = np.unique(
        run.greedy_action_history, axis=0, return_inverse=True
    )
    one_hot = np.eye(mdp.num_actions)  # (A, A) [selected action, action]
    # values (U,) [exact start value per unique policy]
    values = np.array(
        [
            exact_policy_value(mdp, one_hot[actions], gamma)[mdp.start_state]
            for actions in unique_actions
        ]
    )
    final_policy = one_hot[run.greedy_action_history[-1]]  # (S, A)
    # Final-policy samples (num_episodes,) [evaluation episode]
    sampled_returns = np.empty(num_episodes)
    lengths = np.empty(num_episodes, dtype=int)
    for episode in range(num_episodes):
        _, rewards, _ = sample_episode(
            mdp, final_policy, mdp.start_state, action_rng, transition_rng
        )
        sampled_returns[episode] = discounted_returns(rewards, gamma)[0]
        lengths[episode] = len(rewards)
    return {
        "greedy_start_values": np.concatenate(  # (E + 1,) [includes episode zero]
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
    on_run_complete=None,
):
    """Compare one ES baseline with fixed-start epsilon-greedy runs on the same MDP.

    Episodes must terminate under the training and evaluation policies.
    All runs start with the same policy, action values, and zero visit counts.
    At episode zero, evaluate the supplied policy. After each episode, evaluate
    the greedy policy with lowest-index tie breaking. Per-run arrays start with
    method and run axes.

    Call on_run_complete(1), if provided, after each run's evaluation.
    """
    shape = (mdp.num_states, mdp.num_actions)  # (S, A)
    # initial_policy (A,) or (1, A) shared row, (S, A) table, None for uniform
    policy_0 = initial_policy_table(shape, initial_policy)
    q_0 = np.full(shape, initial_q, dtype=float)  # initial_q scalar or (S, A) table
    # Exact start-state value of policy_0 at zero completed training episodes
    initial_start_value = exact_policy_value(mdp, policy_0, gamma)[mdp.start_state]
    # Method labels mapped to training callables
    trainers = {"MC Exploring Starts": mc_exploring_starts}
    for epsilon in epsilon_values:
        # Bind epsilon so the training loop can call every trainer the same way
        trainers[f"ε = {epsilon}"] = partial(mc_epsilon_greedy, epsilon=epsilon)

    # trials list[list[dict]], trials[m] holds the run result dicts for method m
    trials = []
    for train in trainers.values():
        runs = []  # list[dict], runs[r] is the result dict for independent run r
        for index in range(num_runs):
            # Fresh training RNGs with matching seeds across methods at this run index
            actions, transitions, _ = make_rngs(seed, index, 0)
            # Independent training run initialized from policy_0 and q_0
            run, _ = train(
                mdp,
                num_episodes,
                gamma,
                actions,
                transitions,
                initial_policy=policy_0,
                initial_q=q_0,
            )
            # Final-policy rollout RNGs seeded separately from training RNGs
            eval_actions, eval_transitions, _ = make_rngs(seed, index, 1)
            runs.append(
                {
                    # Final state-action tables (S, A)
                    "q": run.q,
                    "return_sums": run.return_sums,
                    "counts": run.counts,
                    "start_counts": run.start_counts,
                    "policies": run.policy,  # Final training policy
                    # Lists of length num_episodes, G_0 and step count per episode
                    "training_returns": run.returns,
                    "training_lengths": run.lengths,
                    # Exact start values, final greedy policy, and sampled rollout logs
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
            if on_run_complete is not None:
                on_run_complete(1)
        trials.append(runs)
    # M methods, R runs per method, E training episodes
    return {
        "initial_policy": policy_0,
        "initial_q": q_0,
        "methods": np.array(list(trainers)),  # (M,)
        "completed_episodes": np.arange(num_episodes + 1),  # (E + 1,)
        # Stack each field over (method, run), preserving the per-run axes
        # q (M, R, S, A), greedy_start_values (M, R, E + 1)
        **{
            field: np.array([[run[field] for run in runs] for runs in trials])
            for field in trials[0][0]  # Keys from the first method's first run
        },
    }
