"""Tabular Dyna-Q with a model learned from deterministic transitions."""

import numpy as np
from numpy.typing import NDArray

from dl_utils.classical_rl.sampling import sample_epsilon_greedy_action
from dl_utils.classical_rl.tabular import TabularMDP
from dl_utils.classical_rl.temporal_difference import q_learning_target


def train_dyna_q(
    mdp: TabularMDP,
    q: NDArray,
    action_rng: np.random.Generator,
    transition_rng: np.random.Generator,
    planning_rng: np.random.Generator,
    *,
    real_steps: int,
    planning_steps: int,
    alpha: float,
    gamma: float,
    epsilon: float,
) -> NDArray:
    """Update Q in place and return the rewards from real environment steps.

    Each run starts with an unobserved model table shaped like Q. It retains the
    latest outcome for each observed pair across episodes. Planning samples
    observed pairs uniformly.
    """

    # Shared update for real and model transitions. q (S, A) [state, action].
    def update_q(pair, transition):
        # pair = (s, a), transition = (s', r, terminated).
        next_state, reward, terminated = transition
        # q[next_state] (A,) supplies the bootstrap for a nonterminal transition.
        target = (
            reward if terminated else q_learning_target(reward, gamma, q[next_state])
        )
        q[pair] += alpha * (target - q[pair])  # Scalar Q(s, a).

    num_states, num_actions = q.shape
    unobserved = (None, None, None)
    # model[s][a] stores the latest (next_state, reward, terminated).
    model: list[list[tuple[int, float, bool] | tuple[None, None, None]]] = [
        [unobserved] * num_actions for _ in range(num_states)
    ]
    seen_pairs = []  # Unique (s, a) pairs in first-visit order.
    rewards = np.empty(real_steps)  # (real_steps,), one reward per real step.
    state = mdp.start_state
    for step in range(real_steps):
        # Epsilon-greedy action using q[state] (A,).
        action = sample_epsilon_greedy_action(q[state], epsilon, action_rng)
        pair = (state, action)
        transition = mdp.sample(state, action, transition_rng)
        update_q(pair, transition)

        if model[state][action] is unobserved:
            seen_pairs.append(pair)
        model[state][action] = transition
        # Sample seen pairs uniformly with replacement, using stored outcomes.
        for _ in range(planning_steps):
            sampled_pair = seen_pairs[planning_rng.integers(len(seen_pairs))]
            sampled_state, sampled_action = sampled_pair
            update_q(sampled_pair, model[sampled_state][sampled_action])

        # Record the real reward and restart at mdp.start_state on termination.
        next_state, reward, terminated = transition
        rewards[step] = reward
        state = mdp.start_state if terminated else next_state
    return rewards  # (real_steps,)
