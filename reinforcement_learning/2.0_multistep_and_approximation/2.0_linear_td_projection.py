"""Compare on-policy linear TD with Bellman and least-squares projections.

Current a9023af reading: 7.2f-value-learning.md sections 1–3 connect MC
regression and semi-gradient TD; section 5 points to the full linear theory.
The exact least-squares projection below is an oracle, not sampled MC training.
Use an ergodic three-state chain and its actual stationary distribution.
Save sampled transitions, weight histories, exact projection references and
across-run learning curves. CPU NumPy; no dataset or pretrained parameters.
"""

from pathlib import Path

import numpy as np

from dl_utils.classical_rl.randomness import make_rngs
from dl_utils.classical_rl.tabular import TabularMDP, exact_policy_value
from dl_utils.filesystem.project_root import infer_project_root
from dl_utils.training.experiment_reporting import create_run, save_report, write_json

PROJECT_ROOT = infer_project_root()
OUTPUT_DIR = PROJECT_ROOT / "output/reinforcement_learning/linear_td_projection"
TRANSITIONS = ((0.8, 0.2, 0.0), (0.0, 0.6, 0.4), (0.3, 0.0, 0.7))
REWARDS = (1.0, -1.0, 0.5)
FEATURES = ((1.0, -1.0), (1.0, 0.0), (1.0, 1.0))
GAMMA = 0.9
NUM_RUNS = 20
NUM_STEPS = 30000
RECORD_EVERY = 100
STEP_SIZE = 0.1
DECAY_SCALE = 1000.0
DECAY_POWER = 0.7
SEED = 42
THEORY_COMMIT = "a9023afa71ebca097dffabf786d770534a16848c"


def main():
    if (
        NUM_RUNS < 2
        or NUM_STEPS < 1
        or RECORD_EVERY < 1
        or NUM_STEPS % RECORD_EVERY
        or not 0 <= GAMMA < 1
        or STEP_SIZE <= 0
        or DECAY_SCALE <= 0
        or not 0.5 < DECAY_POWER <= 1
    ):
        raise ValueError(
            "Require positive aligned budgets and a valid diminishing TD step size."
        )
    transition = np.asarray(TRANSITIONS, dtype=float)
    features = np.asarray(FEATURES, dtype=float)
    reward = np.asarray(REWARDS, dtype=float)
    mdp = TabularMDP(
        transition[:, None, :],
        np.broadcast_to(reward[:, None, None], (3, 1, 3)),
        np.zeros(3, dtype=bool),
    )
    policy = np.ones((3, 1))
    true_value = exact_policy_value(mdp, policy, GAMMA)
    stationary_system = transition.T - np.eye(3)
    stationary_system[-1] = 1
    distribution = np.linalg.solve(stationary_system, [0, 0, 1])
    if not np.allclose(distribution @ transition, distribution) or np.any(
        distribution <= 0
    ):
        raise ValueError(
            "The configured chain needs a positive stationary distribution."
        )
    gram = features.T @ (distribution[:, None] * features)
    A = features.T @ (
        distribution[:, None] * ((np.eye(3) - GAMMA * transition) @ features)
    )
    b = features.T @ (distribution * reward)
    td_weights = np.linalg.solve(A, b)
    ls_weights = np.linalg.solve(gram, features.T @ (distribution * true_value))
    td_value, ls_value = features @ td_weights, features @ ls_weights
    output = create_run(
        OUTPUT_DIR,
        {
            "transitions": transition,
            "rewards": reward,
            "features": features,
            "gamma": GAMMA,
            "num_runs": NUM_RUNS,
            "num_steps": NUM_STEPS,
            "record_every": RECORD_EVERY,
            "step_size": STEP_SIZE,
            "decay_scale": DECAY_SCALE,
            "decay_power": DECAY_POWER,
            "seed": SEED,
            "theory_commit": THEORY_COMMIT,
            "theory_sections": "7.2f-value-learning.md sections 1–3; section 5 linear-theory references",
            "theory_reference_role": "Current value-learning foundation; exact projection systems illustrate the referenced linear theory",
            "seed_recipe": "make_rngs(seed,run,80): actions stream draws stationary initial state; rewards stream samples transitions",
            "weighting": "The actual stationary distribution of the on-policy ergodic chain",
        },
        sources=[
            Path(__file__).resolve().relative_to(PROJECT_ROOT),
            Path("dl_utils/classical_rl/__init__.py"),
            Path("dl_utils/classical_rl/tabular.py"),
            Path("dl_utils/classical_rl/randomness.py"),
            Path("dl_utils/training/experiment_reporting.py"),
        ],
        project_root=PROJECT_ROOT,
    )
    steps = np.arange(0, NUM_STEPS + 1, RECORD_EVERY)
    weight_history = np.zeros((NUM_RUNS, len(steps), features.shape[1]))
    states = np.empty((NUM_RUNS, NUM_STEPS + 1), dtype=np.int64)
    rewards = np.empty((NUM_RUNS, NUM_STEPS))
    seeds = []
    for run in range(NUM_RUNS):
        initial_rng, transition_rng, streams = make_rngs(SEED, run, 80)
        state = int(initial_rng.choice(3, p=distribution))
        states[run, 0] = state
        weights = np.zeros(features.shape[1])
        for step in range(NUM_STEPS):
            next_state, observed_reward, terminated = mdp.sample(
                state, 0, transition_rng
            )
            prediction = float(features[state] @ weights)
            target = observed_reward + GAMMA * (not terminated) * float(
                features[next_state] @ weights
            )
            alpha = STEP_SIZE / (1 + step / DECAY_SCALE) ** DECAY_POWER
            weights += alpha * (target - prediction) * features[state]
            states[run, step + 1], rewards[run, step] = next_state, observed_reward
            state = next_state
            if (step + 1) % RECORD_EVERY == 0:
                weight_history[run, (step + 1) // RECORD_EVERY] = weights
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
    save_report(
        output,
        {
            "Sampled on-policy TD": weighted_rmse,
            "Projected Bellman fixed point": np.full(
                (1, len(steps)), reference_td_error
            ),
            "Least-squares value projection": np.full(
                (1, len(steps)), reference_ls_error
            ),
        },
        steps=steps,
        xlabel="Real on-policy transitions",
        ylabel="Stationary-distribution value RMSE",
        title="Linear TD and two different projection equations",
        metadata={
            "uncertainty": "20 independent sampled learning runs by default; one deterministic trajectory per reference",
            "reference": "Least-squares projection minimizes value error; TD solves A w=b, not that regression",
        },
    )
    save_report(
        output,
        {"Sampled on-policy TD": distance_td},
        steps=steps,
        xlabel="Real on-policy transitions",
        ylabel="Stationary RMSE to the TD fixed point",
        title="Finite-budget convergence toward the TD equation",
        name="fixed_point_distance",
    )
    np.savez_compressed(
        output / "trajectories.npz",
        states=states,
        rewards=rewards,
        weight_history=weight_history,
        recorded_steps=steps,
    )
    write_json(
        output / "references.json",
        {
            "stationary_distribution": distribution,
            "true_value": true_value,
            "A": A,
            "b": b,
            "td_weights": td_weights,
            "ls_weights": ls_weights,
            "td_value": td_value,
            "ls_value": ls_value,
            "td_equation_residual": float(np.linalg.norm(A @ td_weights - b)),
            "ls_projection_residual": float(
                np.linalg.norm(
                    gram @ ls_weights - features.T @ (distribution * true_value)
                )
            ),
        },
    )
    write_json(
        output / "final_states.json",
        {"weights": weight_history[:, -1], "predicted_values": predictions[:, -1]},
    )
    write_json(output / "seeds.json", seeds)
    print(output)
    return output


if __name__ == "__main__":
    main()
