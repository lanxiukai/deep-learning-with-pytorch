"""Retained fixed-data LSTD/TD prediction and LSPI versus tabular FQI control.

Historical formula reference: reading-guide commit
16ff2bc193f898af62d9cc438a9a2a17cc1bb4bc, 7.2g-value-learning.md section 2.4
and 7.2h-batch-value-learning.md sections 2–4. The a9023af curriculum gives
LSTD/LSPI/FQI map references in 7.1 section 6.1; this existing comparison is
retained as an extension, without a separate tutorial or implementation task.
The three-state/two-action task shares the linear-prediction base's
feature idea and adds a real control choice. Collect once; fit only fixed data.
Exact model values are evaluation references, never training labels. CPU NumPy;
save immutable data, moments, policies, independent evaluation and full costs.
"""

import itertools
import time
from pathlib import Path

import numpy as np

from dl_utils.classical_rl.least_squares import lstd_moments, solve_moments
from dl_utils.classical_rl.randomness import make_rngs
from dl_utils.classical_rl.tabular import TabularMDP, exact_policy_value
from dl_utils.filesystem.project_root import infer_project_root
from dl_utils.training.experiment_reporting import create_run, save_report, write_json

PROJECT_ROOT = infer_project_root()
OUTPUT_DIR = PROJECT_ROOT / "output/reinforcement_learning/batch_value_learning"
NUM_RUNS = 10
NUM_TRANSITIONS = 5000
TRANSITIONS_ACTION_0 = ((0.8, 0.2, 0.0), (0.0, 0.6, 0.4), (0.3, 0.0, 0.7))
TRANSITIONS_ACTION_1 = ((0.6, 0.0, 0.4), (0.2, 0.8, 0.0), (0.0, 0.3, 0.7))
EXPECTED_REWARDS = ((1.0, 0.8), (-1.0, -0.2), (0.5, 0.3))
PREDICTION_FEATURES = ((1.0, -1.0), (1.0, 0.0), (1.0, 1.0))
GAMMA = 0.9
RIDGE = 1e-8  # Added to N-normalized moments; changes the empirical system.
TD_PASSES = 5
TD_ALPHA = 0.05
TD_DECAY_SCALE = 5000.0
TD_DECAY_POWER = 0.7
LSPI_MAX_ROUNDS = 20
FQI_MAX_ROUNDS = 100
FQI_TOLERANCE = 1e-8
EVALUATION_EPISODES = 20
EVALUATION_STEPS = 100
SEED = 42
CURRICULUM_COMMIT = "a9023afa71ebca097dffabf786d770534a16848c"
HISTORICAL_THEORY_COMMIT = "16ff2bc193f898af62d9cc438a9a2a17cc1bb4bc"


def make_task():
    transition = np.stack((TRANSITIONS_ACTION_0, TRANSITIONS_ACTION_1), axis=1)
    rewards = np.broadcast_to(
        np.asarray(EXPECTED_REWARDS)[:, :, None], transition.shape
    )
    return TabularMDP(transition, rewards, np.zeros(3, dtype=bool), 1)


def main():
    if (
        min(
            NUM_RUNS,
            NUM_TRANSITIONS,
            TD_PASSES,
            LSPI_MAX_ROUNDS,
            FQI_MAX_ROUNDS,
            EVALUATION_EPISODES,
            EVALUATION_STEPS,
        )
        < 1
        or not 0 <= GAMMA < 1
        or RIDGE < 0
        or TD_ALPHA <= 0
        or TD_DECAY_SCALE <= 0
        or not 0.5 < TD_DECAY_POWER <= 1
        or FQI_TOLERANCE <= 0
    ):
        raise ValueError("Invalid fixed-data, solver or TD configuration.")
    mdp = make_task()
    prediction_features = np.asarray(PREDICTION_FEATURES)
    x = np.array([-1.0, 0.0, 1.0])
    # Full-rank polynomial state basis, blocked by action: linear but tabular-span.
    state_basis = np.column_stack((np.ones(3), x, x**2))
    control_features = np.zeros((3, 2, 6))
    control_features[:, 0, :3], control_features[:, 1, 3:] = state_basis, state_basis
    behavior = np.full((3, 2), 0.5)
    transition_pi = np.einsum("sa,san->sn", behavior, mdp.P)
    stationary_system = transition_pi.T - np.eye(3)
    stationary_system[-1] = 1
    distribution = np.linalg.solve(stationary_system, [0.0, 0.0, 1.0])
    # The following exact systems are evaluation references only.
    true_value = exact_policy_value(mdp, behavior, GAMMA)
    reward_pi = (behavior * mdp.expected_rewards).sum(axis=1)
    population_A = prediction_features.T @ (
        distribution[:, None]
        * ((np.eye(3) - GAMMA * transition_pi) @ prediction_features)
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
            exact_policy_value(mdp, np.eye(2)[list(actions)], GAMMA)
        )
    optimal_value = np.max(values_of_all_policies, axis=0)
    optimal_q = (mdp.P * (mdp.rewards + GAMMA * optimal_value[None, None, :])).sum(
        axis=2
    )
    output = create_run(
        OUTPUT_DIR,
        {
            "num_runs": NUM_RUNS,
            "fixed_transitions_per_run": NUM_TRANSITIONS,
            "P": mdp.P,
            "rewards": mdp.rewards,
            "behavior": behavior,
            "collection_initial_distribution": distribution,
            "control_evaluation_start_state": mdp.start_state,
            "prediction_features": prediction_features,
            "control_features": control_features,
            "gamma": GAMMA,
            "ridge": RIDGE,
            "moment_normalization": "1/N sums; solve(A_N+ridge*I)w=b_N; no hidden pseudoinverse",
            "td_passes": TD_PASSES,
            "td_alpha": TD_ALPHA,
            "td_decay_scale": TD_DECAY_SCALE,
            "td_decay_power": TD_DECAY_POWER,
            "lspi_max_rounds": LSPI_MAX_ROUNDS,
            "fqi_max_rounds": FQI_MAX_ROUNDS,
            "fqi_tolerance": FQI_TOLERANCE,
            "evaluation_episodes": EVALUATION_EPISODES,
            "evaluation_steps": EVALUATION_STEPS,
            "seed": SEED,
            "curriculum_commit": CURRICULUM_COMMIT,
            "curriculum_scope": "Retained extension; current map reference is 7.1 section 6.1, without an implementation task",
            "historical_theory_commit": HISTORICAL_THEORY_COMMIT,
            "historical_theory_reference_role": "Historical formula reference for LSTD, LSPI and FQI",
            "historical_theory_sections": "7.2g-value-learning.md section 2.4; 7.2h-batch-value-learning.md sections 2–4",
            "roles": "Known model defines the teaching environment and stationary collection initial distribution, plus independent oracle references; all fitting uses only fixed sampled transitions. The SAME uniform-policy data support state-value prediction and LSPI/FQI with separately declared features.",
            "seed_recipe": "make_rngs(seed,run,8200) collection; PCG64 SeedSequence(seed,spawn_key=(run,8200,2)) fixed-data TD permutations; independent evaluation ids18200/18201",
        },
        sources=[
            Path(__file__).resolve().relative_to(PROJECT_ROOT),
            Path("dl_utils/classical_rl/__init__.py"),
            Path("dl_utils/classical_rl/tabular.py"),
            Path("dl_utils/classical_rl/least_squares.py"),
            Path("dl_utils/classical_rl/randomness.py"),
            Path("dl_utils/training/experiment_reporting.py"),
        ],
        project_root=PROJECT_ROOT,
    )
    td_errors = np.empty((NUM_RUNS, TD_PASSES + 1))
    td_root_distances = np.empty_like(td_errors)
    lstd_errors = np.empty((NUM_RUNS, 1))
    lstd_population_distances = np.empty_like(lstd_errors)
    exact_control = {
        method: np.empty((NUM_RUNS, 1)) for method in ("LSPI", "Tabular FQI")
    }
    rollout_control = {method: np.empty((NUM_RUNS, 1)) for method in exact_control}
    seeds, diagnostics, counters = [], [], []
    for run in range(NUM_RUNS):
        started = time.perf_counter()
        action_rng, transition_rng, streams = make_rngs(SEED, run, 8200)
        sequence = np.random.SeedSequence(SEED, spawn_key=(run, 8200, 2))
        shuffle_rng = np.random.Generator(np.random.PCG64(sequence))
        seeds.append(
            {
                "run": run,
                "collection_streams": streams,
                "shuffle": {"bit_generator": "PCG64", "seed_sequence": sequence.state},
            }
        )
        states, actions = (
            np.empty(NUM_TRANSITIONS, dtype=int),
            np.empty(NUM_TRANSITIONS, dtype=int),
        )
        rewards, next_states = (
            np.empty(NUM_TRANSITIONS),
            np.empty(NUM_TRANSITIONS, dtype=int),
        )
        terminated, truncated = (
            np.zeros(NUM_TRANSITIONS, dtype=bool),
            np.zeros(NUM_TRANSITIONS, dtype=bool),
        )
        state = int(action_rng.choice(3, p=distribution))
        for index in range(NUM_TRANSITIONS):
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
        A, b = lstd_moments(observed_features, successor_features, rewards, mask, GAMMA)
        lstd_weights, lstd_diagnostic = solve_moments(A, b, RIDGE)
        lstd_value = prediction_features @ lstd_weights
        lstd_errors[run, 0] = np.sqrt(
            np.sum(distribution * (lstd_value - true_value) ** 2)
        )
        lstd_population_distances[run, 0] = np.sqrt(
            np.sum(distribution * (lstd_value - population_td) ** 2)
        )
        weights = np.zeros(prediction_features.shape[1])
        weight_history = [weights.copy()]
        permutations = []
        td_updates = 0
        td_errors[run, 0] = np.sqrt(np.sum(distribution * true_value**2))
        td_root_distances[run, 0] = np.sqrt(np.sum(distribution * lstd_value**2))
        for pass_index in range(TD_PASSES):
            order = shuffle_rng.permutation(NUM_TRANSITIONS)
            permutations.append(order)
            for index in order:
                target = rewards[index] + GAMMA * mask[index] * float(
                    successor_features[index] @ weights
                )
                delta = target - float(observed_features[index] @ weights)
                alpha = TD_ALPHA / (1 + td_updates / TD_DECAY_SCALE) ** TD_DECAY_POWER
                weights += alpha * delta * observed_features[index]
                td_updates += 1
            weight_history.append(weights.copy())
            value = prediction_features @ weights
            td_errors[run, pass_index + 1] = np.sqrt(
                np.sum(distribution * (value - true_value) ** 2)
            )
            td_root_distances[run, pass_index + 1] = np.sqrt(
                np.sum(distribution * (value - lstd_value) ** 2)
            )
        # LSTDQ-LSPI: target policy is frozen BEFORE re-forming each empirical A.
        policy_actions = np.zeros(3, dtype=int)
        phi = control_features[states, actions]
        lspi_q_history, lspi_policies, lspi_matrices, lspi_diagnostics = [], [], [], []
        q_lspi, control_weights = np.zeros((3, 2)), np.zeros(6)
        for _ in range(LSPI_MAX_ROUNDS):
            frozen_actions = policy_actions.copy()
            next_phi = control_features[next_states, frozen_actions[next_states]]
            control_A, control_b = lstd_moments(phi, next_phi, rewards, mask, GAMMA)
            control_weights, solver_info = solve_moments(control_A, control_b, RIDGE)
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
        if np.any(pair_counts == 0):
            raise ValueError(
                "The fixed dataset lacks a state-action pair; no coverage is invented."
            )
        q_fqi = np.zeros((3, 2))
        fqi_history = [q_fqi.copy()]
        fqi_converged = False
        for _ in range(FQI_MAX_ROUNDS):
            old_q = q_fqi.copy()
            labels = rewards + GAMMA * mask * old_q[next_states].max(axis=1)
            sums = np.zeros_like(q_fqi)
            np.add.at(sums, (states, actions), labels)
            q_fqi = sums / pair_counts
            fqi_history.append(q_fqi.copy())
            if np.max(np.abs(q_fqi - old_q)) < FQI_TOLERANCE:
                fqi_converged = True
                break
        eval_raw, evaluation_steps = {}, 0
        for method_index, (method, q) in enumerate(
            (("LSPI", q_lspi), ("Tabular FQI", q_fqi))
        ):
            greedy = np.eye(2)[q.argmax(axis=1)]
            exact_control[method][run, 0] = exact_policy_value(mdp, greedy, GAMMA)[
                mdp.start_state
            ]
            eval_action_rng, eval_transition_rng, streams = make_rngs(
                SEED, run, 18200 + method_index
            )
            seeds.append({"run": run, "phase": method, "evaluation_streams": streams})
            eval_returns = np.empty(EVALUATION_EPISODES)
            eval_lengths, eval_truncated = (
                np.empty(EVALUATION_EPISODES, dtype=int),
                np.empty(EVALUATION_EPISODES, dtype=bool),
            )
            for episode in range(EVALUATION_EPISODES):
                state, total = mdp.start_state, 0.0
                step, done = -1, False
                for step in range(EVALUATION_STEPS):
                    action = int(eval_action_rng.choice(2, p=greedy[state]))
                    state, reward, done = mdp.sample(state, action, eval_transition_rng)
                    total += GAMMA**step * reward
                    if done:
                        break
                eval_returns[episode] = total
                eval_lengths[episode], eval_truncated[episode] = step + 1, not done
                evaluation_steps += step + 1
            rollout_control[method][run, 0] = eval_returns.mean()
            eval_raw[f"{method_index}_returns"] = eval_returns
            eval_raw[f"{method_index}_greedy_policy"] = greedy
            eval_raw[f"{method_index}_lengths"] = eval_lengths
            eval_raw[f"{method_index}_truncated"] = eval_truncated
        np.savez_compressed(
            output / f"run_{run:03d}.npz",
            allow_pickle=False,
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
        diagnostics.append(
            {
                "run": run,
                "lstd": lstd_diagnostic,
                "lspi_solves": lspi_diagnostics,
                "lspi_policy_stable": bool(
                    np.array_equal(policy_actions, lspi_policies[-1])
                ),
                "fqi_stopped_on_tolerance": fqi_converged,
                "lspi_true_q_max_error": float(np.max(np.abs(q_lspi - optimal_q))),
                "fqi_true_q_max_error": float(np.max(np.abs(q_fqi - optimal_q))),
            }
        )
        counters.append(
            {
                "run": run,
                "unique_training_transitions": NUM_TRANSITIONS,
                "prediction_lstd_sample_scan": NUM_TRANSITIONS,
                "prediction_lstd_solves": 1,
                "prediction_td_sample_updates": td_updates,
                "lspi_sample_scans": len(lspi_policies) * NUM_TRANSITIONS,
                "lspi_linear_solves": len(lspi_policies),
                "fqi_target_samples": (len(fqi_history) - 1) * NUM_TRANSITIONS,
                "fqi_full_fits": len(fqi_history) - 1,
                "evaluation_steps": evaluation_steps,
                "seconds": time.perf_counter() - started,
            }
        )
    steps = np.arange(TD_PASSES + 1)
    save_report(
        output,
        {
            "TD over fixed samples": td_errors,
            "Empirical LSTD (already solved)": np.repeat(
                lstd_errors, len(steps), axis=1
            ),
            "Population projected Bellman point": np.full(
                (1, len(steps)),
                np.sqrt(np.sum(distribution * (population_td - true_value) ** 2)),
            ),
            "Least-squares true-value projection": np.full(
                (1, len(steps)),
                np.sqrt(np.sum(distribution * (projection - true_value) ** 2)),
            ),
        },
        steps=steps,
        xlabel="TD passes over the already fixed dataset",
        ylabel="Stationary-distribution value RMSE",
        title="Batch moments versus stochastic TD, same collected data",
        name="prediction",
        metadata={
            "unit": "Independent fixed-data collection plus TD sample-order run",
            "costs": "LSTD uses all fixed samples once before display; TD scans same data repeatedly; no new interactions",
        },
    )
    save_report(
        output,
        {"TD distance to its empirical LSTD reference": td_root_distances},
        steps=steps,
        xlabel="TD fixed-data passes",
        ylabel="Stationary RMSE to empirical LSTD prediction",
        title="Finite-update TD approximation and regularized batch root",
        name="td_moment_distance",
    )
    save_report(
        output,
        {
            **exact_control,
            "Uniform behavior reference": np.array([[true_value[mdp.start_state]]]),
            "Exact optimal reference": np.array([[optimal_value[mdp.start_state]]]),
        },
        steps=np.array([NUM_TRANSITIONS]),
        xlabel="Unique fixed training transitions",
        ylabel="Exact discounted deployed-policy start value",
        title="LSPI versus same-data tabular FQI",
        name="control_exact",
    )
    report = save_report(
        output,
        rollout_control,
        steps=np.array([NUM_TRANSITIONS]),
        xlabel="Unique fixed training transitions",
        ylabel="Independent environment discounted reward prefix",
        title="Final fixed-data policies in fresh environment rollouts",
        name="control_rollout",
    )
    np.savez_compressed(
        output / "references.npz",
        allow_pickle=False,
        stationary_distribution=distribution,
        behavior_policy=behavior,
        true_prediction_value=true_value,
        population_A=population_A,
        population_b=population_b,
        population_td_value=population_td,
        ls_true_value_projection=projection,
        optimal_value=optimal_value,
        optimal_q=optimal_q,
        prediction_features=prediction_features,
        control_features=control_features,
        lstd_population_distances=lstd_population_distances,
    )
    write_json(output / "seeds.json", seeds)
    write_json(output / "diagnostics.json", diagnostics)
    write_json(
        output / "protocol.json",
        {
            "status": "complete",
            "curriculum_commit": CURRICULUM_COMMIT,
            "curriculum_scope": "Retained extension; current map reference is 7.1 section 6.1, without an implementation task",
            "historical_theory_commit": HISTORICAL_THEORY_COMMIT,
            "historical_theory_reference_role": "Historical formula reference for LSTD, LSPI and FQI",
            "historical_theory_sections": "7.2g-value-learning.md section 2.4; 7.2h-batch-value-learning.md sections 2–4",
            "counters": counters,
            "all_runs_retained": True,
            "fixed_data": "Immutable after collection; no model-generated or evaluation transition enters fitting",
            "model_information": "Known model defines the task and stationary collection initialization, and independent exact references; model transitions/values are not queried during LSTD/TD/LSPI/FQI fitting.",
            "collection_initial_distribution": distribution,
            "control_evaluation_start_state": mdp.start_state,
            "prediction_control_distinction": "Same uniform-policy data; 2D state-value approximation versus 6D full-span state-action features; empirical moment root, true-value projection and control return differ",
            "numerics": "Matrices generally nonsymmetric; 1/N normalization; ridge perturbs A_N by RIDGE*I; original and regularized residuals reported separately",
            "evaluation": "Model-based exact references and independent 100-step discounted environment prefixes are separate; no generic method ranking or neural FQI claim",
        },
    )
    print(output)
    print({method: row["mean"] for method, row in report["series"].items()})
    return output


if __name__ == "__main__":
    main()
