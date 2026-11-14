"""Expose divergence in Baird's unnormalized seven-state counterexample.

Current reading at a9023af: 7.2f-value-learning.md section 4. The expected
update is the shared classical mechanism check, not a convergence proof.
Compare the deterministic expected update with independent sampled behavior
chains and action importance weights. Save weight/value diagnostics, exact
features, seeds and raw transitions. Zero rewards; CPU NumPy; no external data.
"""

from pathlib import Path

import numpy as np

from dl_utils.classical_rl.randomness import make_rngs
from dl_utils.filesystem.project_root import infer_project_root
from dl_utils.training.experiment_reporting import create_run, save_report, write_json

PROJECT_ROOT = infer_project_root()
OUTPUT_DIR = PROJECT_ROOT / "output/reinforcement_learning/baird_counterexample"
GAMMA = 0.99
STEP_SIZE = 0.01
NUM_RUNS = 20
NUM_STEPS = 5000
RECORD_EVERY = 10
SEED = 42
INITIAL_WEIGHTS = (1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 10.0, 1.0)
THEORY_COMMIT = "a9023afa71ebca097dffabf786d770534a16848c"


def main():
    if (
        NUM_RUNS < 2
        or NUM_STEPS < 1
        or RECORD_EVERY < 1
        or NUM_STEPS % RECORD_EVERY
        or STEP_SIZE <= 0
        or not 0 <= GAMMA < 1
    ):
        raise ValueError("Require positive aligned budgets and a discounted TD step.")
    features = np.zeros((7, 8))
    features[np.arange(6), np.arange(6)] = 2
    features[:6, 7] = 1
    features[6, 6:] = [1, 2]
    initial = np.asarray(INITIAL_WEIGHTS, dtype=float)
    if initial.shape != (8,) or not np.isfinite(initial).all():
        raise ValueError("The eight initial weights must be finite.")
    output = create_run(
        OUTPUT_DIR,
        {
            "features": features,
            "initial_weights": initial,
            "gamma": GAMMA,
            "step_size": STEP_SIZE,
            "num_runs": NUM_RUNS,
            "num_steps": NUM_STEPS,
            "record_every": RECORD_EVERY,
            "seed": SEED,
            "behavior": "dashed probability6/7 -> uniform upper; solid probability1/7 -> lower",
            "target": "always solid; rho(solid)=7,rho(dashed)=0",
            "rewards": 0,
            "features_normalized": False,
            "theory_commit": THEORY_COMMIT,
            "theory_sections": "7.2f-value-learning.md section 4: Baird counterexample",
            "theory_reference_role": "Current shared classical instability check; deterministic mean update and sampled comparison",
            "seed_recipe": "make_rngs(seed,run,81): actions chooses behavior; rewards samples upper next states and initial uniform state",
        },
        sources=[
            Path(__file__).resolve().relative_to(PROJECT_ROOT),
            Path("dl_utils/classical_rl/__init__.py"),
            Path("dl_utils/classical_rl/randomness.py"),
            Path("dl_utils/training/experiment_reporting.py"),
        ],
        project_root=PROJECT_ROOT,
    )
    steps = np.arange(0, NUM_STEPS + 1, RECORD_EVERY)
    expected_history = np.empty((len(steps), 8))
    expected_history[0] = initial
    weights = initial.copy()
    for step in range(NUM_STEPS):
        values = features @ weights
        # Mean over the uniform behavior-state distribution; no sampling noise.
        weights += STEP_SIZE / 7 * features.T @ (GAMMA * values[6] - values)
        if (step + 1) % RECORD_EVERY == 0:
            expected_history[(step + 1) // RECORD_EVERY] = weights
    sampled_history = np.empty((NUM_RUNS, len(steps), 8))
    sampled_history[:, 0] = initial
    states = np.empty((NUM_RUNS, NUM_STEPS + 1), dtype=np.int64)
    solid_actions = np.empty((NUM_RUNS, NUM_STEPS), dtype=bool)
    seeds = []
    for run in range(NUM_RUNS):
        action_rng, transition_rng, streams = make_rngs(SEED, run, 81)
        state = int(transition_rng.integers(7))
        states[run, 0] = state
        weights = initial.copy()
        for step in range(NUM_STEPS):
            solid = action_rng.random() < 1 / 7
            next_state = 6 if solid else int(transition_rng.integers(6))
            rho = 7.0 if solid else 0.0
            delta = GAMMA * float(features[next_state] @ weights) - float(
                features[state] @ weights
            )
            weights += STEP_SIZE * rho * delta * features[state]
            states[run, step + 1], solid_actions[run, step] = next_state, solid
            state = next_state
            if (step + 1) % RECORD_EVERY == 0:
                sampled_history[run, (step + 1) // RECORD_EVERY] = weights
        seeds.append({"run": run, "streams": streams})
    expected_values, sampled_values = (
        expected_history @ features.T,
        sampled_history @ features.T,
    )
    target_transition = np.zeros((7, 7))
    target_transition[:, 6] = 1
    A = features.T @ (np.eye(7) - GAMMA * target_transition) @ features / 7
    eigenvalues = np.linalg.eigvals(np.eye(8) - STEP_SIZE * A)
    for name, curves, ylabel in (
        (
            "weight_norm",
            {
                "Expected update (deterministic)": np.linalg.norm(
                    expected_history, axis=1
                )[None, :],
                "Importance-weighted sampled TD": np.linalg.norm(
                    sampled_history, axis=2
                ),
            },
            "Euclidean weight norm",
        ),
        (
            "value_error",
            {
                "Expected update (deterministic)": np.sqrt(
                    (expected_values**2).mean(axis=1)
                )[None, :],
                "Importance-weighted sampled TD": np.sqrt(
                    (sampled_values**2).mean(axis=2)
                ),
            },
            "Uniform-state value RMSE (true value zero)",
        ),
    ):
        save_report(
            output,
            curves,
            steps=steps,
            xlabel="Expected updates / sampled behavior transitions",
            ylabel=ylabel,
            title="Baird counterexample: divergence with representable zero values",
            name=name,
            metadata={
                "uncertainty": "One deterministic reference; independent complete sampled runs",
                "interpretation": "Growth is an instability diagnostic, not successful optimization",
                "feature_scaling": "Unnormalized 7.2f-value-learning.md section 4 features",
            },
        )
    np.savez_compressed(
        output / "trajectories.npz",
        states=states,
        solid_actions=solid_actions,
        sampled_weight_history=sampled_history,
        expected_weight_history=expected_history,
        recorded_steps=steps,
    )
    write_json(
        output / "diagnostics.json",
        {
            "expected_update_spectral_radius": float(np.max(np.abs(eigenvalues))),
            "expected_update_eigenvalues": [
                [float(value.real), float(value.imag)] for value in eigenvalues
            ],
            "initial_weight_norm": float(np.linalg.norm(initial)),
            "final_expected_weight_norm": float(np.linalg.norm(expected_history[-1])),
            "final_sampled_weight_norms": np.linalg.norm(
                sampled_history[:, -1], axis=1
            ),
            "true_values": np.zeros(7),
            "reward": 0,
            "unstable_mean_direction": bool(np.max(np.abs(eigenvalues)) > 1 + 1e-10),
        },
    )
    write_json(output / "seeds.json", seeds)
    print(output)
    return output


if __name__ == "__main__":
    main()
