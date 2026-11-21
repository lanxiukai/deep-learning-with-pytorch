"""Linear temporal-difference and batch value-learning computations."""

import itertools

import numpy as np

from dl_utils.classical_rl.dynamic_programming import exact_policy_value
from dl_utils.classical_rl.least_squares import lstd_moments, solve_moments
from dl_utils.classical_rl.randomness import make_rngs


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


def linear_td_references(mdp, transition, features, reward, gamma):
    """Solve the exact and projected values for the linear TD task."""
    policy = np.ones((3, 1))
    true_value = exact_policy_value(mdp, policy, gamma)
    stationary_system = transition.T - np.eye(3)
    stationary_system[-1] = 1
    distribution = np.linalg.solve(stationary_system, [0, 0, 1])
    gram = features.T @ (distribution[:, None] * features)
    A = features.T @ (
        distribution[:, None] * ((np.eye(3) - gamma * transition) @ features)
    )
    b = features.T @ (distribution * reward)
    td_weights = np.linalg.solve(A, b)
    ls_weights = np.linalg.solve(gram, features.T @ (distribution * true_value))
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


def run_batch_value_learning(
    mdp,
    behavior,
    prediction_features,
    control_features,
    distribution,
    true_value,
    population_td,
    optimal_q,
    run,
    *,
    base_seed,
    gamma,
    num_transitions,
    td_passes,
    td_alpha,
    td_decay_power,
    td_decay_scale,
    lspi_max_rounds,
    fqi_max_rounds,
    fqi_tolerance,
    ridge,
    evaluation_episodes,
    evaluation_step_limit,
):
    """Fit and independently evaluate one set of fixed-data tabular learners."""
    td_errors = np.empty(td_passes + 1)
    td_root_distances = np.empty_like(td_errors)
    exact_control, rollout_control = {}, {}
    action_rng, transition_rng, streams = make_rngs(base_seed, run, 8200)
    sequence = np.random.SeedSequence(base_seed, spawn_key=(run, 8200, 2))
    shuffle_rng = np.random.Generator(np.random.PCG64(sequence))
    seed_records = [
        {
            "run": run,
            "collection_streams": streams,
            "shuffle": {"bit_generator": "PCG64", "seed_sequence": sequence.state},
        },
    ]
    states, actions = (
        np.empty(num_transitions, dtype=int),
        np.empty(num_transitions, dtype=int),
    )
    rewards, next_states = (
        np.empty(num_transitions),
        np.empty(num_transitions, dtype=int),
    )
    terminated, truncated = (
        np.zeros(num_transitions, dtype=bool),
        np.zeros(num_transitions, dtype=bool),
    )
    state = int(action_rng.choice(3, p=distribution))
    for index in range(num_transitions):
        action = int(action_rng.choice(2, p=behavior[state]))
        successor, reward, done = mdp.sample(state, action, transition_rng)
        (
            states[index],
            actions[index],
            rewards[index],
            next_states[index],
            terminated[index],
        ) = state, action, reward, successor, done
        state = successor
    truncated[-1] = not terminated[-1]  # The fixed collection window is external.
    for array in (states, actions, rewards, next_states, terminated, truncated):
        array.setflags(write=False)
    mask = 1 - terminated.astype(float)
    observed_features, successor_features = (
        prediction_features[states],
        prediction_features[next_states],
    )
    A, b = lstd_moments(observed_features, successor_features, rewards, mask, gamma)
    lstd_weights, lstd_diagnostic = solve_moments(A, b, ridge)
    lstd_value = prediction_features @ lstd_weights
    lstd_error = np.sqrt(np.sum(distribution * (lstd_value - true_value) ** 2))
    lstd_population_distance = np.sqrt(
        np.sum(distribution * (lstd_value - population_td) ** 2)
    )
    weights = np.zeros(prediction_features.shape[1])
    weight_history = [weights.copy()]
    permutations = []
    td_updates = 0
    td_errors[0] = np.sqrt(np.sum(distribution * true_value**2))
    td_root_distances[0] = np.sqrt(np.sum(distribution * lstd_value**2))
    for pass_index in range(td_passes):
        order = shuffle_rng.permutation(num_transitions)
        permutations.append(order)
        for index in order:
            target = rewards[index] + gamma * mask[index] * float(
                successor_features[index] @ weights
            )
            delta = target - float(observed_features[index] @ weights)
            alpha = td_alpha / (1 + td_updates / td_decay_scale) ** td_decay_power
            weights += alpha * delta * observed_features[index]
            td_updates += 1
        weight_history.append(weights.copy())
        value = prediction_features @ weights
        td_errors[pass_index + 1] = np.sqrt(
            np.sum(distribution * (value - true_value) ** 2)
        )
        td_root_distances[pass_index + 1] = np.sqrt(
            np.sum(distribution * (value - lstd_value) ** 2)
        )
    # LSTDQ-LSPI: target policy is frozen BEFORE re-forming each empirical A.
    policy_actions = np.zeros(3, dtype=int)
    phi = control_features[states, actions]
    lspi_q_history, lspi_policies, lspi_matrices, lspi_diagnostics = [], [], [], []
    q_lspi, control_weights = np.zeros((3, 2)), np.zeros(6)
    for _ in range(lspi_max_rounds):
        frozen_actions = policy_actions.copy()
        next_phi = control_features[next_states, frozen_actions[next_states]]
        control_A, control_b = lstd_moments(phi, next_phi, rewards, mask, gamma)
        control_weights, solver_info = solve_moments(control_A, control_b, ridge)
        q_lspi = np.einsum("sad,d->sa", control_features, control_weights)
        improved = q_lspi.argmax(axis=1)  # Fixed lowest-index exact ties.
        lspi_q_history.append(q_lspi.copy())
        lspi_policies.append(frozen_actions)
        lspi_matrices.append(control_A)
        lspi_diagnostics.append(solver_info)
        policy_actions = improved
        if np.array_equal(improved, frozen_actions):
            break
    # Same-data tabular FQI: complete old-Q labels precede each full regression.
    pair_counts = np.zeros((3, 2), dtype=int)
    np.add.at(pair_counts, (states, actions), 1)
    q_fqi = np.zeros((3, 2))
    fqi_history = [q_fqi.copy()]
    fqi_converged = False
    for _ in range(fqi_max_rounds):
        old_q = q_fqi.copy()
        labels = rewards + gamma * mask * old_q[next_states].max(axis=1)
        sums = np.zeros_like(q_fqi)
        np.add.at(sums, (states, actions), labels)
        q_fqi = sums / pair_counts
        fqi_history.append(q_fqi.copy())
        if np.max(np.abs(q_fqi - old_q)) < fqi_tolerance:
            fqi_converged = True
            break
    eval_raw, evaluation_steps = {}, 0
    for method_index, (method, q) in enumerate(
        (("LSPI", q_lspi), ("Tabular FQI", q_fqi))
    ):
        greedy = np.eye(2)[q.argmax(axis=1)]
        exact_control[method] = exact_policy_value(mdp, greedy, gamma)[mdp.start_state]
        eval_action_rng, eval_transition_rng, streams = make_rngs(
            base_seed, run, 18200 + method_index
        )
        seed_records.append(
            {"run": run, "phase": method, "evaluation_streams": streams}
        )
        eval_returns = np.empty(evaluation_episodes)
        eval_lengths, eval_truncated = (
            np.empty(evaluation_episodes, dtype=int),
            np.empty(evaluation_episodes, dtype=bool),
        )
        for episode in range(evaluation_episodes):
            state, total = mdp.start_state, 0.0
            step, done = -1, False
            for step in range(evaluation_step_limit):
                action = int(eval_action_rng.choice(2, p=greedy[state]))
                state, reward, done = mdp.sample(state, action, eval_transition_rng)
                total += gamma**step * reward
                if done:
                    break
            eval_returns[episode] = total
            eval_lengths[episode], eval_truncated[episode] = step + 1, not done
            evaluation_steps += step + 1
        rollout_control[method] = eval_returns.mean()
        eval_raw[f"{method_index}_returns"] = eval_returns
        eval_raw[f"{method_index}_greedy_policy"] = greedy
        eval_raw[f"{method_index}_lengths"] = eval_lengths
        eval_raw[f"{method_index}_truncated"] = eval_truncated
    arrays = dict(
        states=states,
        actions=actions,
        rewards=rewards,
        next_states=next_states,
        terminated=terminated,
        truncated=truncated,
        behavior_probability=behavior[states, actions],
        prediction_A=A,
        prediction_b=b,
        lstd_weights=lstd_weights,
        td_weight_history=np.asarray(weight_history),
        td_sample_permutations=np.asarray(permutations),
        lspi_q_history=np.asarray(lspi_q_history),
        lspi_evaluated_policies=np.asarray(lspi_policies),
        lspi_matrices=np.asarray(lspi_matrices),
        lspi_final_weights=control_weights,
        lspi_final_improved_policy=policy_actions,
        fqi_q_history=np.asarray(fqi_history),
        pair_counts=pair_counts,
        **eval_raw,
    )
    diagnostic = {
        "run": run,
        "lstd": lstd_diagnostic,
        "lspi_solves": lspi_diagnostics,
        "lspi_policy_stable": bool(np.array_equal(policy_actions, lspi_policies[-1])),
        "fqi_stopped_on_tolerance": fqi_converged,
        "lspi_true_q_max_error": float(np.max(np.abs(q_lspi - optimal_q))),
        "fqi_true_q_max_error": float(np.max(np.abs(q_fqi - optimal_q))),
    }
    counter = {
        "run": run,
        "unique_training_transitions": num_transitions,
        "prediction_lstd_sample_scan": num_transitions,
        "prediction_lstd_solves": 1,
        "prediction_td_sample_updates": td_updates,
        "lspi_sample_scans": len(lspi_policies) * num_transitions,
        "lspi_linear_solves": len(lspi_policies),
        "fqi_target_samples": (len(fqi_history) - 1) * num_transitions,
        "fqi_full_fits": len(fqi_history) - 1,
        "evaluation_steps": evaluation_steps,
    }
    return (
        td_errors,
        td_root_distances,
        lstd_error,
        lstd_population_distance,
        exact_control,
        rollout_control,
        arrays,
        seed_records,
        diagnostic,
        counter,
    )


def batch_value_references(mdp, behavior, prediction_features, gamma):
    """Compute the stationary and exact references for the three-state task."""
    transition_pi = np.einsum("sa,san->sn", behavior, mdp.P)
    stationary_system = transition_pi.T - np.eye(3)
    stationary_system[-1] = 1
    distribution = np.linalg.solve(stationary_system, [0.0, 0.0, 1.0])
    # The following exact systems are evaluation references only.
    true_value = exact_policy_value(mdp, behavior, gamma)
    reward_pi = (behavior * mdp.expected_rewards).sum(axis=1)
    population_A = prediction_features.T @ (
        distribution[:, None]
        * ((np.eye(3) - gamma * transition_pi) @ prediction_features)
    )
    population_b = prediction_features.T @ (distribution * reward_pi)
    population_td = prediction_features @ np.linalg.solve(population_A, population_b)
    projection = prediction_features @ np.linalg.solve(
        prediction_features.T @ (distribution[:, None] * prediction_features),
        prediction_features.T @ (distribution * true_value),
    )
    values_of_all_policies = []
    for actions in itertools.product(range(2), repeat=3):
        values_of_all_policies.append(
            exact_policy_value(mdp, np.eye(2)[list(actions)], gamma)
        )
    optimal_value = np.max(values_of_all_policies, axis=0)
    optimal_q = (mdp.P * (mdp.rewards + gamma * optimal_value[None, None, :])).sum(
        axis=2
    )
    return (
        distribution,
        true_value,
        population_A,
        population_b,
        population_td,
        projection,
        optimal_value,
        optimal_q,
    )
