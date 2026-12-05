"""Compare DDPG and TD3 on CartPole with a continuously adjustable force.

Both agents scale position and pole angle by their failure limits. Bias-free
tanh actors give equal and opposite forces when the state is reflected.
TD3 lowers its actor learning rate after 4,000 environment steps.
"""

import csv
from functools import partial

import numpy as np
import torch

from dl_utils.deep_rl.deterministic_policy_gradient import DDPG, TD3, train_with_replay
from dl_utils.deep_rl.environments import ContinuousCartPole
from dl_utils.deep_rl.experiment_support import (
    evaluate_policy,
    reset_experiment_dir,
    save_cartpole_trajectory,
    save_experiment_curve,
)
from dl_utils.filesystem.project_root import infer_project_root

OUTPUT_DIR = infer_project_root() / "output/rl/deep_rl/ddpg_td3"
SEED = 7
TRAIN_STEPS = 20_000
REPLAY_CAPACITY = TRAIN_STEPS
BATCH_SIZE = 64
HIDDEN_DIM = 64
GAMMA = 0.99
TAU = 0.005
DDPG_ACTOR_LR = 3e-4
TD3_INITIAL_ACTOR_LR = 1e-4
TD3_FINAL_ACTOR_LR = 1e-5
TD3_ACTOR_LR_DECAY_STEP = 4_000
CRITIC_LR = 1e-3
EXPLORATION_STD = 0.5  # Standard deviation in normalized force units.
TARGET_NOISE_STD = 0.2
NOISE_CLIP = 0.5
POLICY_DELAY = 2  # TD3 critic batches per actor and target update.
EVALUATION_INTERVAL = 2000
EVALUATION_SEEDS = range(900_000, 900_100)


def run_method(agent, folder):
    returns = []

    def on_step(step):
        if step == TD3_ACTOR_LR_DECAY_STEP and isinstance(agent, TD3):
            # The training callback runs after this step's optimizer updates.
            for group in agent.actor_optimizer.param_groups:
                group["lr"] = TD3_FINAL_ACTOR_LR
        if step % EVALUATION_INTERVAL == 0 or step == TRAIN_STEPS:
            result = evaluate_policy(
                ContinuousCartPole, agent.actor.act, EVALUATION_SEEDS
            )
            returns.append(result["returns"])

    on_step(0)
    actor = train_with_replay(
        ContinuousCartPole(),
        agent,
        seed=SEED,
        steps=TRAIN_STEPS,
        batch_size=BATCH_SIZE,
        replay_capacity=REPLAY_CAPACITY,
        exploration_std=EXPLORATION_STD,
        on_step=on_step,
    )
    folder.mkdir()
    save_cartpole_trajectory(
        folder, ContinuousCartPole(), actor, EVALUATION_SEEDS, returns[-1]
    )
    full_scores = np.count_nonzero(
        returns[-1] == ContinuousCartPole.default_max_episode_steps
    )
    print(
        f"{type(agent).__name__}: final mean return {returns[-1].mean():.2f}, "
        f"{full_scores}/{len(returns[-1])} full-score episodes."
    )
    return np.mean(returns, axis=1)


def main():
    torch.set_num_threads(1)
    reset_experiment_dir(OUTPUT_DIR)
    methods = {
        "DDPG": partial(DDPG, actor_lr=DDPG_ACTOR_LR),
        "TD3": partial(
            TD3,
            actor_lr=TD3_INITIAL_ACTOR_LR,
            policy_delay=POLICY_DELAY,
            target_noise_std=TARGET_NOISE_STD,
            noise_clip=NOISE_CLIP,
        ),
    }
    scores, budgets = {}, []
    for name, make_agent in methods.items():
        torch.manual_seed(SEED)
        agent = make_agent(
            ContinuousCartPole.observation_dim,
            ContinuousCartPole.action_low,
            ContinuousCartPole.action_high,
            hidden_dim=HIDDEN_DIM,
            critic_lr=CRITIC_LR,
            gamma=GAMMA,
            tau=TAU,
            actor_bias=False,
            input_scale=ContinuousCartPole.observation_scale,
        )
        scores[name] = run_method(agent, OUTPUT_DIR / name.lower())
        budgets.append(
            (
                name,
                TRAIN_STEPS,
                agent.critic_batches,
                agent.critic_batches * len(agent.critics),
                agent.actor_updates,
            )
        )

    with (OUTPUT_DIR / "updates.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            (
                "method",
                "environment_steps",
                "critic_batches",
                "critic_network_updates",
                "actor_updates",
            )
        )
        writer.writerows(budgets)
    milestones = [*range(0, TRAIN_STEPS, EVALUATION_INTERVAL), TRAIN_STEPS]
    save_experiment_curve(
        OUTPUT_DIR,
        "evaluation",
        milestones,
        scores,
        xlabel="Training environment steps",
        ylabel="Mean deterministic episode return",
        title="DDPG and TD3 on continuous CartPole",
    )
    print(OUTPUT_DIR)
    return OUTPUT_DIR


if __name__ == "__main__":
    main()
