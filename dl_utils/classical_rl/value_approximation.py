"""Online linear TD, projected values, and Baird's counterexample."""

import numpy as np

from dl_utils.classical_rl.dynamic_programming import exact_policy_value, policy_model
from dl_utils.classical_rl.experiment_support import make_rngs


def run_linear_td_projection(
    mdp,
    features,
    distribution,
    true_value,
    td_value,
    ls_value,
    *,
    base_seed,
    gamma,
    step_size,
    decay_power,
    decay_scale,
    num_runs,
    num_steps,
    record_every,
    on_run_complete=None,
):
    """Sample online linear TD and compare its estimates with two references."""
    steps = np.arange(0, num_steps + 1, record_every)
    weight_history = np.zeros((num_runs, len(steps), features.shape[1]))
    states = np.empty((num_runs, num_steps + 1), dtype=np.int64)
    rewards = np.empty((num_runs, num_steps))
    seeds = []
    for run in range(num_runs):
        initial_rng, transition_rng, streams = make_rngs(base_seed, run, 80)
        state = int(initial_rng.choice(3, p=distribution))
        states[run, 0] = state
        weights = np.zeros(features.shape[1])
        for step in range(num_steps):
            next_state, observed_reward, terminated = mdp.sample(
                state, 0, transition_rng
            )
            prediction = float(features[state] @ weights)
            target = observed_reward + gamma * (not terminated) * float(
                features[next_state] @ weights
            )
            alpha = step_size / (1 + step / decay_scale) ** decay_power
            weights += alpha * (target - prediction) * features[state]
            states[run, step + 1], rewards[run, step] = next_state, observed_reward
            state = next_state
            if (step + 1) % record_every == 0:
                weight_history[run, (step + 1) // record_every] = weights
        seeds.append({"run": run, "streams": streams})
        if on_run_complete is not None:
            on_run_complete(1)
    predictions = weight_history @ features.T
    weighted_rmse = np.sqrt(
        ((predictions - true_value) ** 2 * distribution).sum(axis=2)
    )
    distance_td = np.sqrt(((predictions - td_value) ** 2 * distribution).sum(axis=2))
    reference_td_error = float(
        np.sqrt(np.sum(distribution * (td_value - true_value) ** 2))
    )
    reference_ls_error = float(
        np.sqrt(np.sum(distribution * (ls_value - true_value) ** 2))
    )
    return (
        steps,
        weight_history,
        states,
        rewards,
        seeds,
        predictions,
        weighted_rmse,
        distance_td,
        reference_td_error,
        reference_ls_error,
    )


def run_baird_counterexample(
    features,
    initial,
    *,
    base_seed,
    gamma,
    step_size,
    num_runs,
    num_steps,
    record_every,
    on_run_complete=None,
):
    """Compute expected and sampled updates on Baird's task."""
    steps = np.arange(0, num_steps + 1, record_every)
    expected_history = np.empty((len(steps), 8))
    expected_history[0] = initial
    weights = initial.copy()
    for step in range(num_steps):
        values = features @ weights
        # Mean over the uniform behavior-state distribution; no sampling noise.
        weights += step_size / 7 * features.T @ (gamma * values[6] - values)
        if (step + 1) % record_every == 0:
            expected_history[(step + 1) // record_every] = weights
    sampled_history = np.empty((num_runs, len(steps), 8))
    sampled_history[:, 0] = initial
    states = np.empty((num_runs, num_steps + 1), dtype=np.int64)
    solid_actions = np.empty((num_runs, num_steps), dtype=bool)
    seeds = []
    for run in range(num_runs):
        action_rng, transition_rng, streams = make_rngs(base_seed, run, 81)
        state = int(transition_rng.integers(7))
        states[run, 0] = state
        weights = initial.copy()
        for step in range(num_steps):
            solid = action_rng.random() < 1 / 7
            next_state = 6 if solid else int(transition_rng.integers(6))
            rho = 7.0 if solid else 0.0
            delta = gamma * float(features[next_state] @ weights) - float(
                features[state] @ weights
            )
            weights += step_size * rho * delta * features[state]
            states[run, step + 1], solid_actions[run, step] = next_state, solid
            state = next_state
            if (step + 1) % record_every == 0:
                sampled_history[run, (step + 1) // record_every] = weights
        seeds.append({"run": run, "streams": streams})
        if on_run_complete is not None:
            on_run_complete(1)
    expected_values, sampled_values = (
        expected_history @ features.T,
        sampled_history @ features.T,
    )
    target_transition = np.zeros((7, 7))
    target_transition[:, 6] = 1
    A = features.T @ (np.eye(7) - gamma * target_transition) @ features / 7
    eigenvalues = np.linalg.eigvals(np.eye(8) - step_size * A)
    return (
        steps,
        expected_history,
        sampled_history,
        states,
        solid_actions,
        seeds,
        expected_values,
        sampled_values,
        eigenvalues,
    )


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
    """Solve the exact and projected values for the continuing linear TD task."""
    policy = np.ones((3, 1))
    true_value = exact_policy_value(mdp, policy, gamma)
    stationary_system = transition.T - np.eye(3)
    stationary_system[-1] = 1
    distribution = np.linalg.solve(stationary_system, [0, 0, 1])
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
