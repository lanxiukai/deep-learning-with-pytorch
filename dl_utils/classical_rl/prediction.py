"""Fixed-policy trajectory sampling and one-step TD prediction errors."""

from itertools import count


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
