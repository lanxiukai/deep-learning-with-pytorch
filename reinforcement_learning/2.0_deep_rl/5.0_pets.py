"""Learn continuous CartPole dynamics and plan with PETS (Chua et al., 2018).

Fit the probabilistic dynamics ensemble on real transitions from uniformly
random actions. Collect subsequent batches under MPC and refit the ensemble
on accumulated real transitions after each batch.
The real environment draws an independent pole angular acceleration disturbance
at each step. The ensemble learns this variability from observed transitions.

At each real step, CEM compares action sequences by the mean undiscounted
return of their particles through termination or the horizon, with zero tail
value. Each particle draws one ensemble member for its whole trajectory
(TS_infinite) and samples a next observation at each simulated step. Execute
the first action of the final mean sequence and replan from the observed state.

Evaluate each fitted planner on the same independent real episodes and export
the best trajectory from the final fit. On separate real transitions, report
the ensemble's one-step pole angular velocity RMSE and estimate its process
noise from the members' predictive variances.
"""

import csv
from functools import partial
from itertools import count

import numpy as np
import torch
from tqdm import tqdm

from dl_utils.deep_rl.dynamics import DynamicsModelEnsemble
from dl_utils.deep_rl.environments import ContinuousCartPole
from dl_utils.deep_rl.experiment_support import (
    reset_experiment_dir,
    save_experiment_curve,
    save_recorded_cartpole_trajectory,
)
from dl_utils.deep_rl.pets import CEMConfig, evaluate_planner_trajectories, train_pets
from dl_utils.deep_rl.sampling import sample_uniform_action
from dl_utils.filesystem.project_root import infer_project_root

OUTPUT_DIR = infer_project_root() / "output/rl/deep_rl/pets"
SEED = 7
POLE_ACCEL_NOISE_STD = 0.5  # rad/s² per real environment step
WARMUP_STEPS = 600
NUM_ROUNDS = 3
STEPS_PER_ROUND = 200
NUM_MEMBERS = 5  # L, number of dynamics ensemble members
HIDDEN_DIM = 48
MODEL_LR = 1e-3
MODEL_EPOCHS = 60  # epochs per member in each fit
MODEL_BATCH_SIZE = 64  # B_train, maximum transitions per training minibatch
# T = horizon in steps, N = candidates per iteration, I = CEM iterations.
# N_elite = elites retained per iteration, K = particles per candidate sequence.
CEM = CEMConfig(horizon=24, candidates=40, elites=8, iterations=3, particles=5)
EVALUATION_SEEDS = range(900_000, 900_004)
PREDICTION_SEEDS = range(910_000, 910_012)


def main():
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    reset_experiment_dir(OUTPUT_DIR)
    exploration_rng, fit_rng, planning_rng, prediction_rng = np.random.default_rng(
        SEED
    ).spawn(4)
    reset_seeds = count(SEED * 10_000)
    env_factory = partial(ContinuousCartPole, pole_accel_noise_std=POLE_ACCEL_NOISE_STD)
    env = env_factory()
    model = DynamicsModelEnsemble(
        env.observation_dim,
        len(env.action_low),
        num_members=NUM_MEMBERS,
        hidden_dim=HIDDEN_DIM,
        lr=MODEL_LR,
    )

    evaluation_steps, mean_returns = [], []
    final_step = WARMUP_STEPS + NUM_ROUNDS * STEPS_PER_ROUND

    def evaluate(real_steps, plan):
        with tqdm(
            EVALUATION_SEEDS,
            desc=f"PETS evaluation at {real_steps} steps",
            unit="episode",
            leave=False,
        ) as seeds:
            trajectories = list(
                evaluate_planner_trajectories(
                    plan, seeds, seed=SEED, env_factory=env_factory
                )
            )
        evaluation_steps.append(real_steps)
        mean_returns.append(np.mean([episode.total_return for episode in trajectories]))
        if real_steps == final_step:
            best = max(trajectories, key=lambda episode: episode.total_return)
            save_recorded_cartpole_trajectory(
                OUTPUT_DIR, env, best, len(trajectories), policy_label="PETS planner"
            )

    with tqdm(
        total=1 + NUM_ROUNDS, desc="PETS training and evaluation", unit="fit"
    ) as progress:
        train_pets(
            env,
            model,
            reset_seeds,
            cem=CEM,
            warmup_steps=WARMUP_STEPS,
            num_rounds=NUM_ROUNDS,
            steps_per_round=STEPS_PER_ROUND,
            fit_epochs=MODEL_EPOCHS,
            batch_size=MODEL_BATCH_SIZE,
            exploration_rng=exploration_rng,
            fit_rng=fit_rng,
            planning_rng=planning_rng,
            on_fit=progress.update,
            on_evaluate=evaluate,
        )
    rmse, noise_std = _one_step_metrics(model, prediction_rng, env_factory)
    save_experiment_curve(
        OUTPUT_DIR,
        "evaluation",
        evaluation_steps,
        {"PETS": mean_returns},
        xlabel="Real training environment steps",
        ylabel="Mean real episode return",
        title="PETS on continuous CartPole",
    )
    mean_return = mean_returns[-1]
    with (OUTPUT_DIR / "summary.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            (
                "mean_return",
                "one_step_angular_velocity_noise_std_rad_s",
                "one_step_angular_velocity_rmse_rad_s",
            )
        )
        writer.writerow((mean_return, noise_std, rmse))
    print(f"PETS mean real episode return {mean_return:.2f}.")
    print(
        f"Held-out one-step pole angular velocity noise std {noise_std:.4f} rad/s "
        f"(RMSE {rmse:.4f} rad/s)."
    )
    print(OUTPUT_DIR)
    return OUTPUT_DIR


def _one_step_metrics(model, rng, env_factory):
    states, actions, next_obs_history = [], [], []
    for seed in PREDICTION_SEEDS:
        env = env_factory()
        state = env.reset(seed)
        while True:
            action = sample_uniform_action(env, rng)
            next_obs, _, terminated, truncated, _ = env.step(action)
            states.append(state)
            actions.append(action)
            next_obs_history.append(next_obs)
            state = next_obs
            if terminated or truncated:
                break
    if not states:
        raise ValueError("at least one held-out transition is required")

    means, variances = model.predict(
        np.repeat(states, model.num_members, axis=0),
        np.repeat(actions, model.num_members, axis=0),
        np.tile(np.arange(model.num_members), len(states)),
    )
    predicted = means[:, 3].reshape(len(states), model.num_members).mean(axis=1)
    actual = np.asarray(next_obs_history)[:, 3]
    rmse = np.sqrt(np.mean((predicted - actual) ** 2))
    # Within-member variance estimates the one-step process noise.
    noise_std = np.sqrt(variances[:, 3].mean())
    return rmse, noise_std


if __name__ == "__main__":
    main()
