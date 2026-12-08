"""Learn continuous CartPole dynamics and plan with PETS (Chua et al., 2018).

Fit the probabilistic dynamics ensemble on real transitions from uniformly
random actions. Collect subsequent batches under MPC and refit the ensemble
on accumulated real transitions after each batch.

At each real step, CEM compares action sequences by the mean undiscounted
return of their particles through termination or the horizon, with zero tail
value. Each particle draws one ensemble member for its whole trajectory
(TS_infinite) and samples a successor at every simulated step. Execute the
first action of the final mean sequence and replan from the observed state.

Evaluate the frozen controller on independent episodes. Measure prediction
RMSE on separate real trajectories using the same starting windows at every
horizon and averaging the members' open-loop conditional-mean rollouts.
"""

import csv
from itertools import count
from time import perf_counter

import numpy as np
import torch

from dl_utils.deep_rl.dynamics import DynamicsEnsemble
from dl_utils.deep_rl.environments import ContinuousCartPole
from dl_utils.deep_rl.experiment_support import reset_experiment_dir
from dl_utils.deep_rl.planning import CEMConfig, cem_plan, evaluate_planner
from dl_utils.deep_rl.sampling import ReplayBuffer, collect_real_steps
from dl_utils.filesystem.project_root import infer_project_root

OUTPUT_DIR = infer_project_root() / "output/rl/model_based_rl/pets"
SEED = 7
INITIAL_REAL_STEPS = 600
COLLECTION_ROUNDS = 3
STEPS_PER_ROUND = 200
NUM_MEMBERS = 5
HIDDEN_DIM = 48
MODEL_EPOCHS = 20
MODEL_BATCH_SIZE = 64
CEM = CEMConfig(horizon=24, candidates=40, elites=8, iterations=3, particles=5)
EVALUATION_SEEDS = range(900_000, 900_004)
PREDICTION_SEEDS = range(910_000, 910_012)
PREDICTION_HORIZONS = (1, 5, 15)


def _random_action(env, rng):
    return rng.uniform(env.action_low, env.action_high).astype(np.float32)


def _prediction_errors(model, rng):
    horizon = max(PREDICTION_HORIZONS)
    starts, action_windows, successors = [], [], []
    for seed in PREDICTION_SEEDS:
        env = ContinuousCartPole()
        observations, actions = [env.reset(seed)], []
        while True:
            action = _random_action(env, rng)
            successor, _, terminated, truncated, _ = env.step(action)
            actions.append(action)
            observations.append(successor)
            if terminated or truncated:
                break
        for start in range(len(actions) - horizon + 1):
            starts.append(observations[start])
            action_windows.append(actions[start : start + horizon])
            successors.append(observations[start + 1 : start + horizon + 1])
    if not starts:
        raise ValueError("no held-out action window spans the prediction horizon")

    # Flatten windows and members into one batch. Each member predicts the
    # next state from its own previous mean under the recorded action sequence.
    means = np.repeat(np.asarray(starts), model.num_members, axis=0)
    members = np.tile(np.arange(model.num_members), len(starts))
    actions = np.asarray(action_windows)
    truth = np.asarray(successors)
    rows = []
    for step in range(1, horizon + 1):
        step_actions = np.repeat(actions[:, step - 1], model.num_members, axis=0)
        means, _ = model.predict(means, step_actions, members)
        if step in PREDICTION_HORIZONS:
            prediction = means.reshape(len(starts), model.num_members, -1).mean(axis=1)
            rmse = np.sqrt(np.mean((prediction - truth[:, step - 1]) ** 2, axis=0))
            rows.append(
                {
                    "horizon_steps": step,
                    "windows": len(starts),
                    "position_rmse_m": rmse[0],
                    "velocity_rmse_m_s": rmse[1],
                    "angle_rmse_rad": rmse[2],
                    "angular_velocity_rmse_rad_s": rmse[3],
                }
            )
    return rows


def _write_csv(name, rows):
    with (OUTPUT_DIR / f"{name}.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _save_prediction_plot(rows):
    from dl_utils.plot._backend import pyplot as plt

    metrics = (
        ("position_rmse_m", "Cart position (m)"),
        ("velocity_rmse_m_s", "Cart velocity (m/s)"),
        ("angle_rmse_rad", "Pole angle (rad)"),
        ("angular_velocity_rmse_rad_s", "Pole angular velocity (rad/s)"),
    )
    horizons = [row["horizon_steps"] for row in rows]
    figure, axes = plt.subplots(2, 2, figsize=(8, 5), sharex=True, layout="constrained")
    for axis, (field, label) in zip(axes.flat, metrics, strict=True):
        axis.plot(horizons, [row[field] for row in rows], marker="o")
        axis.set(ylabel=label, xticks=horizons, ylim=(0, None))
        axis.grid(axis="y", alpha=0.3)
    figure.suptitle("PETS prediction RMSE on held-out real trajectories")
    figure.supxlabel("Open-loop horizon (steps)")
    figure.savefig(OUTPUT_DIR / "prediction.png", dpi=160)
    plt.close(figure)


def train_pets(env, reset_seeds, *, exploration_rng, fit_rng, planning_rng):
    """Fit the dynamics ensemble and return it with the planner and training metrics."""
    action_dim = len(env.action_low)
    replay = ReplayBuffer(
        INITIAL_REAL_STEPS + COLLECTION_ROUNDS * STEPS_PER_ROUND,
        env.observation_dim,
        action_dim=action_dim,
    )
    model = DynamicsEnsemble(
        env.observation_dim, action_dim, num_members=NUM_MEMBERS, hidden_dim=HIDDEN_DIM
    )

    def plan(state, rng):
        return cem_plan(state, model, rng, config=CEM)

    training_model_steps = 0

    def training_action(state):
        nonlocal training_model_steps
        result = plan(state, planning_rng)
        training_model_steps += result.model_steps
        return result.action

    training_start = perf_counter()
    observation = collect_real_steps(
        env,
        env.reset(next(reset_seeds)),
        lambda _: _random_action(env, exploration_rng),
        replay,
        INITIAL_REAL_STEPS,
        reset_seeds,
    )
    training_rows = []
    fit_seconds = 0.0

    def fit_model():
        nonlocal fit_seconds
        fit_start = perf_counter()
        model.fit(replay, fit_rng, epochs=MODEL_EPOCHS, batch_size=MODEL_BATCH_SIZE)
        fit_seconds += perf_counter() - fit_start
        training_rows.append(
            {
                "real_steps": len(replay),
                "planning_model_steps": training_model_steps,
                "fit_seconds": fit_seconds,
                "training_seconds": perf_counter() - training_start,
            }
        )

    fit_model()
    for _ in range(COLLECTION_ROUNDS):
        observation = collect_real_steps(
            env, observation, training_action, replay, STEPS_PER_ROUND, reset_seeds
        )
        fit_model()
    return model, plan, training_rows


def main():
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    reset_experiment_dir(OUTPUT_DIR)
    exploration_rng, fit_rng, planning_rng, prediction_rng = np.random.default_rng(
        SEED
    ).spawn(4)
    reset_seeds = count(SEED * 10_000)
    env = ContinuousCartPole()
    model, plan, training_rows = train_pets(
        env,
        reset_seeds,
        exploration_rng=exploration_rng,
        fit_rng=fit_rng,
        planning_rng=planning_rng,
    )
    _write_csv("training", training_rows)
    prediction_rows = _prediction_errors(model, prediction_rng)
    _write_csv("prediction", prediction_rows)
    _save_prediction_plot(prediction_rows)

    evaluation = evaluate_planner(plan, EVALUATION_SEEDS, seed=SEED)
    _write_csv("evaluation", evaluation)
    returns = [episode["return"] for episode in evaluation]
    full_scores = returns.count(env.max_episode_steps)
    decisions = sum(episode["steps"] for episode in evaluation)
    milliseconds = 1000 * sum(row["decision_seconds"] for row in evaluation) / decisions
    model_steps = sum(row["model_steps"] for row in evaluation) / decisions
    real_steps = training_rows[-1]["real_steps"]
    print(
        f"PETS used {real_steps:,} real training steps. Mean evaluation return "
        f"{np.mean(returns):.2f} ({full_scores}/{len(returns)} full-score episodes)."
    )
    print(
        f"Mean decision cost {model_steps:,.0f} model steps and {milliseconds:.2f} ms."
    )
    print(OUTPUT_DIR)
    return OUTPUT_DIR


if __name__ == "__main__":
    main()
