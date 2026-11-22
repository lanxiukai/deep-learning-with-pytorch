"""Fixed-policy trajectory sampling and tabular prediction on a shared batch."""

from itertools import count

import numpy as np


def prediction_steps(mdp, policy, action_rng, transition_rng, max_steps=None):
    """Yield transitions under the fixed policy, stopping on termination or the cap."""
    state = mdp.start_state
    steps = count() if max_steps is None else range(max_steps)
    for _ in steps:
        action = int(action_rng.choice(mdp.num_actions, p=policy[state]))
        successor, reward, terminated = mdp.sample(state, action, transition_rng)
        yield state, reward, successor, terminated
        if terminated:
            break
        state = successor


def sample_prediction_fragment(mdp, policy, action_rng, transition_rng, max_steps=None):
    """Return states (including the actual endpoint), rewards and true termination."""
    states, rewards = [mdp.start_state], []
    terminated = False
    for _, reward, successor, terminated in prediction_steps(
        mdp, policy, action_rng, transition_rng, max_steps
    ):
        states.append(successor)
        rewards.append(reward)
    return states, rewards, terminated


def td_error(values, state, reward, successor, terminated, gamma):
    """Compute the one-step prediction error from the pre-update value table."""
    target = reward if terminated else reward + gamma * values[successor]
    return target - values[state]


def empirical_td_fixed_point(transition_counts, reward_sums, terminal, gamma):
    """Solve the mean TD(0) error equation on states visited in complete episodes."""
    visits = transition_counts.sum(axis=1)
    covered = (visits > 0) & ~terminal
    values = np.full(len(visits), np.nan)  # Unvisited nonterminals have no equation.
    values[terminal] = 0.0
    # N_s v(s) - gamma sum_x N_sx v(x) = sum of rewards observed at s.
    system = (
        np.diag(visits[covered]) - gamma * transition_counts[np.ix_(covered, covered)]
    )
    values[covered] = np.linalg.solve(system, reward_sums[covered])
    return values
