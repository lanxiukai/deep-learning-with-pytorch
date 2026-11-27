"""Sample fixed-policy trajectories from finite environments."""

from operator import index

from dl_utils.classical_rl.rl_math import epsilon_greedy_probabilities


def sample_epsilon_greedy_action(values, epsilon, rng):
    """Sample one action from the epsilon-greedy distribution."""
    # values (A,) [Q(s, :)], epsilon () [probability of uniform exploration]
    probabilities = epsilon_greedy_probabilities(values, epsilon)  # (A,)
    # A = len(values), draw a in [0, A) with probability probabilities[a].
    return int(rng.choice(len(values), p=probabilities))  # () [Python int action index]


def _transitions(
    mdp, policy, state, action_rng, transition_rng, *, first_action=None, max_steps=None
):
    t = 0
    while max_steps is None or t < max_steps:
        action = (
            first_action
            if t == 0 and first_action is not None
            else int(action_rng.choice(mdp.num_actions, p=policy[state]))
        )
        successor, reward, terminated = mdp.sample(state, action, transition_rng)
        yield state, action, reward, successor, terminated
        if terminated:
            break
        state = successor
        t += 1


def sample_episode(
    mdp, policy, state, action_rng, transition_rng, *, first_action=None, max_steps=None
):
    """Collect state-action pairs and rewards, optionally prescribing the first action."""
    pairs, rewards = [], []
    terminated = False
    for source, action, reward, _, terminated in _transitions(
        mdp,
        policy,
        state,
        action_rng,
        transition_rng,
        first_action=first_action,
        max_steps=max_steps,
    ):
        pairs.append((source, action))
        rewards.append(reward)
    return pairs, rewards, terminated


def prediction_steps(mdp, policy, action_rng, transition_rng, max_steps=None):
    """Yield fixed-policy transitions starting at the environment's initial state."""
    limit = None if max_steps is None else index(max_steps)
    for state, _, reward, successor, terminated in _transitions(
        mdp, policy, mdp.start_state, action_rng, transition_rng, max_steps=limit
    ):
        yield state, reward, successor, terminated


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
