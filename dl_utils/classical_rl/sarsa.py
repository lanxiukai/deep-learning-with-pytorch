"""One-step Sarsa and Expected Sarsa on a finite MDP."""

from dl_utils.classical_rl.tabular_updates import epsilon_greedy_probabilities


def sarsa_target(reward, gamma, next_values, next_action):
    """Bootstrap from the next action sampled by the behavior policy."""
    return reward + gamma * next_values[next_action]


def expected_sarsa_target(reward, gamma, next_values, epsilon):
    """Average the successor action values under the epsilon-greedy policy."""
    probabilities = epsilon_greedy_probabilities(next_values, epsilon)
    return reward + gamma * (probabilities @ next_values)


def train_sarsa_episode(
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
    expected=False,
):
    state, action = mdp.start_state, None
    score, length, terminated = 0.0, 0, False
    for length in range(1, max_episode_steps + 1):
        if action is None:
            probabilities = epsilon_greedy_probabilities(q[state], epsilon)
            action = int(action_rng.choice(mdp.num_actions, p=probabilities))
        successor, reward, terminated = mdp.sample(state, action, transition_rng)
        next_action = None
        if terminated:
            target = reward
        elif expected:
            target = expected_sarsa_target(reward, gamma, q[successor], epsilon)
        else:
            probabilities = epsilon_greedy_probabilities(q[successor], epsilon)
            next_action = int(action_rng.choice(mdp.num_actions, p=probabilities))
            target = sarsa_target(reward, gamma, q[successor], next_action)
        q[state, action] += alpha * (target - q[state, action])
        counts[state, action] += 1
        score += reward
        # Sarsa executes the action used in its target on the next step.
        state, action = successor, next_action
        if terminated:
            break
    return score, length, state, terminated
