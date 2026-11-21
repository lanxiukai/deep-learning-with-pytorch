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

import time
from pathlib import Path

import numpy as np
from tqdm import tqdm

from dl_utils.classical_rl.batch_value_learning import (
    batch_value_references,
    run_batch_value_learning,
)
from dl_utils.classical_rl.tabular import TabularMDP
from dl_utils.filesystem.project_root import infer_project_root
from dl_utils.training.experiment_reporting import create_run, save_report, write_json

PROJECT_ROOT = infer_project_root()
OUTPUT_DIR = PROJECT_ROOT / "output/rl/classical_rl/batch_value_learning"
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
    mdp = make_task()
    prediction_features = np.asarray(PREDICTION_FEATURES)
    x = np.array([-1.0, 0.0, 1.0])
    # Full-rank polynomial state basis, blocked by action: linear but tabular-span.
    state_basis = np.column_stack((np.ones(3), x, x**2))
    control_features = np.zeros((3, 2, 6))
    control_features[:, 0, :3], control_features[:, 1, 3:] = state_basis, state_basis
    behavior = np.full((3, 2), 0.5)
    (
        distribution,
        true_value,
        population_A,
        population_b,
        population_td,
        projection,
        optimal_value,
        optimal_q,
    ) = batch_value_references(mdp, behavior, prediction_features, GAMMA)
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
            Path("dl_utils/classical_rl/batch_value_learning.py"),
            Path("dl_utils/classical_rl/__init__.py"),
            Path("dl_utils/classical_rl/tabular.py"),
            Path("dl_utils/classical_rl/dynamic_programming.py"),
            Path("dl_utils/classical_rl/experiment_support.py"),
            Path("dl_utils/training/experiment_reporting.py"),
            Path("dl_utils/filesystem/directories.py"),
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
    for run in tqdm(range(NUM_RUNS), desc="Batch value learning", unit="run"):
        started = time.perf_counter()
        (
            td_errors[run],
            td_root_distances[run],
            lstd_errors[run, 0],
            lstd_population_distances[run, 0],
            run_exact,
            run_rollout,
            arrays,
            seed_records,
            diagnostic,
            counter,
        ) = run_batch_value_learning(
            mdp,
            behavior,
            prediction_features,
            control_features,
            distribution,
            true_value,
            population_td,
            optimal_q,
            run,
            base_seed=SEED,
            gamma=GAMMA,
            num_transitions=NUM_TRANSITIONS,
            td_passes=TD_PASSES,
            td_alpha=TD_ALPHA,
            td_decay_power=TD_DECAY_POWER,
            td_decay_scale=TD_DECAY_SCALE,
            lspi_max_rounds=LSPI_MAX_ROUNDS,
            fqi_max_rounds=FQI_MAX_ROUNDS,
            fqi_tolerance=FQI_TOLERANCE,
            ridge=RIDGE,
            evaluation_episodes=EVALUATION_EPISODES,
            evaluation_step_limit=EVALUATION_STEPS,
        )
        for method in run_exact:
            exact_control[method][run, 0] = run_exact[method]
            rollout_control[method][run, 0] = run_rollout[method]
        seeds.extend(seed_records)
        np.savez_compressed(output / f"run_{run:03d}.npz", allow_pickle=False, **arrays)
        diagnostics.append(diagnostic)
        counters.append({**counter, "seconds": time.perf_counter() - started})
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
