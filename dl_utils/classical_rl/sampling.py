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
    # policy (S, A) [pi(a | s)], max_steps [None for no step cap]
    t = 0  # transition index, with state starting at S_0
    while max_steps is None or t < max_steps:
        # Use first_action at t = 0 if supplied, else draw from policy[state] (A,).
        action = (
            first_action
            if t == 0 and first_action is not None
            else int(action_rng.choice(mdp.num_actions, p=policy[state]))
        )
        next_state, reward, terminated = mdp.sample(state, action, transition_rng)
        # Five scalars (S_t, A_t, R_{t+1}, S_{t+1}, terminal flag)
        yield state, action, reward, next_state, terminated
        if terminated:
            break  # The terminal transition has already been yielded.
        state = next_state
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
    # Normalize integer-like step caps to Python int.
    limit = None if max_steps is None else index(max_steps)
    for state, _, reward, next_state, terminated in _transitions(
        mdp, policy, mdp.start_state, action_rng, transition_rng, max_steps=limit
    ):
        # Four scalars (S_t, R_{t+1}, S_{t+1}, terminal flag), with A_t read as _.
        yield state, reward, next_state, terminated


def sample_prediction_fragment(mdp, policy, action_rng, transition_rng, max_steps=None):
    """Return states (including the actual endpoint), rewards and true termination."""
    states, rewards = [mdp.start_state], []
    terminated = False
    for _, reward, next_state, terminated in prediction_steps(
        mdp, policy, action_rng, transition_rng, max_steps
    ):
        states.append(next_state)
        rewards.append(reward)
    return states, rewards, terminated
