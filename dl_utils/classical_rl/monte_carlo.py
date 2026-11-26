"""Episodic Monte Carlo control on finite tabular tasks."""

from functools import partial
from itertools import chain

import numpy as np
from numpy.typing import ArrayLike

from dl_utils.classical_rl.dynamic_programming import exact_policy_value
from dl_utils.classical_rl.experiment_support import make_rngs
from dl_utils.classical_rl.tabular import initial_policy_table
from dl_utils.classical_rl.tabular_updates import discounted_returns


def sample_episode(
    mdp, policy, state, action_rng, transition_rng, *, first_action=None, max_steps=None
):
    """Follow a fixed policy with an optional prescribed first action and step limit."""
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
        self.initial_policy = policy.copy()
        self.policy = policy
        self.q = np.full(policy.shape, initial_q, dtype=float)
        # Totals for this run
        # Sum of discounted returns per (s, a) across all episodes
        self.return_sums = np.zeros_like(self.q)
        self.counts = np.zeros(policy.shape, dtype=int)  # Total visits per (s, a)
        self.cumulative_weights = self.counts  # On-policy visits have unit weight.
        self.start_counts = np.zeros_like(self.counts)  # Episodes starting with (s, a)
        # History lists indexed by completed episode in this run
        self.returns = []  # list[float], discounted return G_0 per episode
        self.lengths = []  # list[int], number of steps per episode
        self.policy_history = []  # (S, A) learned policy after each episode
        self.greedy_action_history = []  # list of (S,) arrays of greedy action indices

    def record_visit(self, pair, g):
        self.return_sums[pair] += g
        self.counts[pair] += 1

    def record_episode(self, pairs, start_return):
        self.start_counts[pairs[0]] += 1
        self.returns.append(start_return)
        self.lengths.append(len(pairs))
        self.policy_history.append(self.policy.copy())
        self.greedy_action_history.append(self.q.argmax(axis=1))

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
            self.record_visit(pair, g)
            self.q[pair] = self.return_sums[pair] / self.counts[pair]

            state, _ = pair
            # Improve self.policy[state] (A,) using the updated self.q[state] (A,)
            greedy_action = self.q[state].argmax()  # First maximizer on a tie.
            # pi(a | s) = epsilon / A + (1 - epsilon) * 1[a == greedy_action]
            self.policy[state].fill(exploration_per_action)
            self.policy[state, greedy_action] += 1.0 - epsilon

        self.record_episode(pairs, g)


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


def mc_off_policy_control(
    mdp,
    num_episodes,
    gamma,
    action_rng,
    transition_rng,
    *,
    epsilon,
    initial_q: ArrayLike = 0.0,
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
        run.record_episode(pairs, returns[0])
    return run, run.policy  # (S, A) final greedy target policy


def compare_mc_control(
    mdp,
    epsilon_values,
    *,
    num_runs,
    num_episodes,
    gamma,
    seed,
    off_policy_epsilon_values=None,
    initial_policy: ArrayLike | None = None,
    initial_q: ArrayLike = 0.0,
    on_run_complete=None,
):
    """Compare exploring starts, epsilon-greedy and off-policy MC on the same MDP.

    By default, both epsilon-greedy behavior sweeps use the same epsilon values.
    Both curves start at each method's initial policy value. Off-policy MC starts
    greedy with respect to initial_q. The other methods start from initial_policy.
    After each episode, evaluate the learned policy and greedy execution from Q.
    Per-run arrays start with method and run axes.

    Call on_run_complete(1), if provided, after each run's evaluation.
    """
    shape = (mdp.num_states, mdp.num_actions)  # (S, A)
    # initial_policy (A,) or (1, A) shared row, (S, A) table, None for uniform
    policy_0 = initial_policy_table(shape, initial_policy)
    q_0 = np.full(shape, initial_q, dtype=float)  # initial_q scalar or (S, A) table
    # All snapshots have shape (S, A). Solve each distinct policy once across runs and curves.
    value_cache = {}
    one_hot = np.eye(mdp.num_actions)

    def start_value_curve(initial, policies):
        values = []
        for policy in chain((initial,), policies):
            key = policy.tobytes()
            if key not in value_cache:
                value_cache[key] = exact_policy_value(mdp, policy, gamma)[
                    mdp.start_state
                ]
            values.append(value_cache[key])
        return values

    trainers = {
        "MC Exploring Starts": partial(mc_exploring_starts, initial_policy=policy_0)
    }
    epsilon_values = tuple(dict.fromkeys(epsilon_values))
    for epsilon in epsilon_values:
        trainers[f"ε = {epsilon}"] = partial(
            mc_epsilon_greedy, epsilon=epsilon, initial_policy=policy_0
        )
    if off_policy_epsilon_values is None:
        off_policy_epsilon_values = epsilon_values
    for epsilon in dict.fromkeys(off_policy_epsilon_values):
        trainers[f"Off-policy MC (ε = {epsilon})"] = partial(
            mc_off_policy_control, epsilon=epsilon
        )

    # trials list[list[dict]], trials[m] holds the run result dicts for method m
    trials = []
    for train in trainers.values():
        runs = []  # list[dict], runs[r] is the result dict for independent run r
        for index in range(num_runs):
            # Fresh training RNGs with matching seeds across methods at this run index
            actions, transitions, _ = make_rngs(seed, index, 0)
            run, _ = train(
                mdp,
                num_episodes,
                gamma,
                actions,
                transitions,
                initial_q=q_0,
            )
            runs.append(
                {
                    # Final state-action tables (S, A)
                    "q": run.q,
                    "return_sums": run.return_sums,
                    "counts": run.counts,
                    "cumulative_weights": run.cumulative_weights,
                    "start_counts": run.start_counts,
                    "policies": run.policy,  # Final learned policy
                    "greedy_policies": one_hot[run.q.argmax(axis=1)],
                    # Lists of length num_episodes, G_0 and step count per episode
                    "training_returns": run.returns,
                    "training_lengths": run.lengths,
                    "policy_start_values": start_value_curve(
                        run.initial_policy, run.policy_history
                    ),
                    "greedy_start_values": start_value_curve(
                        run.initial_policy,
                        (one_hot[actions] for actions in run.greedy_action_history),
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
        # q (M, R, S, A), both start-value curves (M, R, E + 1)
        **{
            field: np.array([[run[field] for run in runs] for runs in trials])
            for field in trials[0][0]  # Keys from the first method's first run
        },
    }
