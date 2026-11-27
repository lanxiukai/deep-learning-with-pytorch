"""Tabular Q-learning and greedy targets for comparing two estimators."""

from dl_utils.classical_rl.tabular_updates import (
    epsilon_greedy_probabilities,
    q_learning_error,
)


def greedy_target(reward, gamma, selector, evaluator):
    """Evaluate the selector's greedy successor action with the supplied evaluator."""
    return reward + gamma * evaluator[selector.argmax()]


def train_q_learning_episode(
    mdp,
    q,
    counts,
    action_rng,
    transition_rng,
    *,
    alpha,
    epsilon,
    gamma,
    max_episode_steps,
):
    state = mdp.start_state
    score, length, terminated = 0.0, 0, False
    for length in range(1, max_episode_steps + 1):
        probabilities = epsilon_greedy_probabilities(q[state], epsilon)
        action = int(action_rng.choice(mdp.num_actions, p=probabilities))
        transition = mdp.sample(state, action, transition_rng)
        pair = (state, action)
        q[pair] += alpha * q_learning_error(q, pair, transition, gamma)
        counts[pair] += 1
        state, reward, terminated = transition
        score += reward
        if terminated:
            break
    return score, length, state, terminated
