"""Compare MBPO and real-only SAC on continuous CartPole.

Both actors share their initialization, uniform-action warm-up, collection and
SAC update schedules, batch size, and deterministic real evaluation seeds.
MBPO fits a probabilistic dynamics ensemble to real transitions and replaces
its synthetic replay each round. Each SAC batch uses REAL_BATCH_FRACTION of
real samples rounded to a whole number. Rollouts use CartPole's known reward
and failure rule. Both actors run directly in the real environment at evaluation.
The trajectory plot and animation show each actor's best final evaluation episode.

Based on Janner et al. (2019), When to Trust Your Model.
"""

import csv

import torch
from tqdm import tqdm

from dl_utils.deep_rl.dynamics import DynamicsModelEnsemble
from dl_utils.deep_rl.environments import ContinuousCartPole
from dl_utils.deep_rl.experiment_support import (
    evaluate_policy,
    reset_experiment_dir,
    save_cartpole_trajectory,
    save_experiment_curve,
)
from dl_utils.deep_rl.mbpo import ModelReplayConfig, train_sac
from dl_utils.deep_rl.sac import SAC
from dl_utils.filesystem.project_root import infer_project_root

OUTPUT_DIR = infer_project_root() / "output/rl/deep_rl/mbpo"
SEED = 7
REAL_STEPS = 6_000
WARMUP_STEPS = 500
STEPS_PER_ROUND = 100
UPDATES_PER_REAL_STEP = 2
BATCH_SIZE = 64
HIDDEN_DIM = 64
ACTOR_LR = 3e-4
CRITIC_LR = 1e-3
GAMMA = 0.99
TAU = 0.005
TEMPERATURE = 0.5
MODEL_MEMBERS = 5
MODEL_HIDDEN_DIM = 64
MODEL_LR = 1e-3
MODEL_EPOCHS = 8
MODEL_BATCH_SIZE = 128
MODEL_BRANCHES = 512
ROLLOUT_HORIZON = 1
REAL_BATCH_FRACTION = 0.5
EVALUATION_INTERVAL = 500  # real environment steps
EVALUATION_SEEDS = range(900_000, 900_100)


def main():
    torch.set_num_threads(1)
    reset_experiment_dir(OUTPUT_DIR)
    curves, budgets = {}, []
    total_rounds = len(range(WARMUP_STEPS, REAL_STEPS, STEPS_PER_ROUND))
    for method in ("SAC", "MBPO"):
        env = ContinuousCartPole()
        with torch.random.fork_rng(devices=[]):
            torch.set_rng_state(torch.Generator().manual_seed(SEED).get_state())
            agent = SAC(
                env.observation_dim,
                env.action_low,
                env.action_high,
                hidden_dim=HIDDEN_DIM,
                actor_lr=ACTOR_LR,
                critic_lr=CRITIC_LR,
                gamma=GAMMA,
                tau=TAU,
                temperature=TEMPERATURE,
                actor_bias=False,
                input_scale=env.observation_scale,
            )

        dynamics, model_config = None, None
        if method == "MBPO":
            with torch.random.fork_rng(devices=[]):
                torch.set_rng_state(torch.Generator().manual_seed(SEED + 4).get_state())
                dynamics = DynamicsModelEnsemble(
                    env.observation_dim,
                    len(env.action_low),
                    num_members=MODEL_MEMBERS,
                    hidden_dim=MODEL_HIDDEN_DIM,
                    lr=MODEL_LR,
                )
            model_config = ModelReplayConfig(
                fit_epochs=MODEL_EPOCHS,
                fit_batch_size=MODEL_BATCH_SIZE,
                branches=MODEL_BRANCHES,
                horizon=ROLLOUT_HORIZON,
                real_fraction=REAL_BATCH_FRACTION,
            )

        means = {}

        with tqdm(
            total=total_rounds, desc=f"{method} training", unit="round"
        ) as progress:

            def evaluate(step, actor, means=means, method=method):
                if step:
                    progress.update(1)
                if step != REAL_STEPS and step % EVALUATION_INTERVAL:
                    return
                with tqdm(
                    EVALUATION_SEEDS,
                    desc=f"{method} evaluation at {step} steps",
                    unit="episode",
                    leave=False,
                ) as seeds:
                    result = evaluate_policy(
                        ContinuousCartPole, actor.deterministic_action, seeds
                    )
                means[step] = result["returns"].mean()
                if step == REAL_STEPS:
                    folder = OUTPUT_DIR / method.lower()
                    folder.mkdir()
                    save_cartpole_trajectory(
                        folder,
                        ContinuousCartPole(),
                        actor,
                        EVALUATION_SEEDS,
                        result["returns"],
                        policy_label=method,
                    )

            budget = train_sac(
                env,
                agent,
                seed=SEED,
                real_steps=REAL_STEPS,
                warmup_steps=WARMUP_STEPS,
                steps_per_round=STEPS_PER_ROUND,
                updates_per_real_step=UPDATES_PER_REAL_STEP,
                batch_size=BATCH_SIZE,
                dynamics=dynamics,
                model_config=model_config,
                on_step=evaluate,
            )
        budgets.append({"method": method, **budget})
        curves[method] = means
        print(
            f"{method} final mean real episode return {means[REAL_STEPS]:.2f}.",
            flush=True,
        )

    evaluation_steps = list(curves["SAC"])
    save_experiment_curve(
        OUTPUT_DIR,
        "evaluation",
        evaluation_steps,
        {
            method: [means[step] for step in evaluation_steps]
            for method, means in curves.items()
        },
        xlabel="Real training environment steps",
        ylabel="Mean deterministic episode return",
        title="SAC and MBPO on continuous CartPole",
    )
    with (OUTPUT_DIR / "budgets.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(budgets[0]))
        writer.writeheader()
        writer.writerows(budgets)
    print(OUTPUT_DIR)
    return OUTPUT_DIR


if __name__ == "__main__":
    main()
