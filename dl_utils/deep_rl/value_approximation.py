"""Linear MC and semi-gradient TD updates and their population projections."""

import numpy as np

from dl_utils.classical_rl.dynamic_programming import exact_policy_value
from dl_utils.classical_rl.rl_math import discounted_returns
from dl_utils.classical_rl.tabular import policy_model


def update_linear_td(weights, x, next_x, reward, gamma, step_size):
    """Take a semi-gradient TD(0) step. A terminal transition has no next features."""
    next_value = 0.0 if next_x is None else next_x @ weights
    target = reward + gamma * next_value
    weights += step_size * (target - x @ weights) * x


def update_linear_mc_td_episode(
    states, rewards, features, mc_weights, td_weights, gamma, step_size
):
    """Every visit gives each learner one update in the same chronological order."""
    returns = discounted_returns(rewards, gamma)
    for t, (state, successor, reward, full_return) in enumerate(
        zip(states[:-1], states[1:], rewards, returns, strict=True)
    ):
        x = features[state]
        mc_weights += step_size * (full_return - x @ mc_weights) * x
        next_x = features[successor] if t + 1 < len(rewards) else None
        update_linear_td(td_weights, x, next_x, reward, gamma, step_size)


def _linear_projections(transition, features, reward, true_value, distribution, gamma):
    """Weighted value regression and the zero expected semi-gradient TD update."""
    gram = features.T @ (distribution[:, None] * features)
    A = features.T @ (
        distribution[:, None] * (features - gamma * (transition @ features))
    )
    b = features.T @ (distribution * reward)
    td_weights = np.linalg.solve(A, b)
    ls_weights = np.linalg.solve(gram, features.T @ (distribution * true_value))
    return gram, A, b, td_weights, ls_weights


def episodic_projection_references(mdp, policy, features, true_value, gamma):
    """Project under a proper policy's per-visit distribution and full-rank features."""
    nonterminal = ~mdp.terminal
    rewards, transition = policy_model(mdp, policy)
    kernel = transition[np.ix_(nonterminal, nonterminal)]
    start = (np.arange(mdp.num_states) == mdp.start_state)[nonterminal]
    # visits = start + P.T @ visits. Sampling ends on entry to a terminal.
    visits = np.linalg.solve(np.eye(len(kernel)) - kernel.T, start)
    distribution = np.zeros(mdp.num_states)
    distribution[nonterminal] = visits / visits.sum()
    _, _, _, td_weights, mc_weights = _linear_projections(
        kernel,
        features[nonterminal],
        rewards[nonterminal],
        true_value[nonterminal],
        distribution[nonterminal],
        gamma,
    )
    return distribution, mc_weights, td_weights


def linear_td_references(mdp, transition, features, reward, gamma):
    """Solve the exact and projected values for an ergodic single-action chain."""
    policy = np.ones((mdp.num_states, 1))
    true_value = exact_policy_value(mdp, policy, gamma)
    stationary_system = transition.T - np.eye(mdp.num_states)
    stationary_system[-1] = 1
    normalization = np.zeros(mdp.num_states)
    normalization[-1] = 1
    distribution = np.linalg.solve(stationary_system, normalization)
    gram, A, b, td_weights, ls_weights = _linear_projections(
        transition, features, reward, true_value, distribution, gamma
    )
    td_value, ls_value = features @ td_weights, features @ ls_weights
    return (
        true_value,
        distribution,
        gram,
        A,
        b,
        td_weights,
        ls_weights,
        td_value,
        ls_value,
    )
