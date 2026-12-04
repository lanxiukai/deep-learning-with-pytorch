"""Train Soft Actor-Critic on CartPole with a continuously adjustable force.

Sample the bounded Gaussian actor in training and execute its squashed mean
for evaluation. Set TARGET_ENTROPY to a value such as -1.0 to learn the
temperature.
"""

import csv

import numpy as np
import torch

from dl_utils.deep_rl.environments import ContinuousCartPole
from dl_utils.deep_rl.experiment_support import (
    evaluate_policy,
    reset_experiment_dir,
    save_cartpole_trajectory,
    save_experiment_curve,
)
from dl_utils.deep_rl.sampling import train_with_replay
from dl_utils.deep_rl.soft_actor_critic import SAC
from dl_utils.filesystem.project_root import infer_project_root

OUTPUT_DIR = infer_project_root() / "output/rl/deep_rl/sac"
SEED = 7
TRAIN_STEPS = 20_000
REPLAY_CAPACITY = TRAIN_STEPS
BATCH_SIZE = 64
HIDDEN_DIM = 64
GAMMA = 0.99
TAU = 0.005
ACTOR_LR = 3e-4
CRITIC_LR = 1e-3
TEMPERATURE = 0.5
TARGET_ENTROPY: float | None = None
TEMPERATURE_LR = 3e-4
EVALUATION_INTERVAL = 2000
EVALUATION_SEEDS = range(900_000, 900_100)


def main():
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    reset_experiment_dir(OUTPUT_DIR)
    env = ContinuousCartPole()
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
        target_entropy=TARGET_ENTROPY,
        temperature_lr=TEMPERATURE_LR,
        actor_bias=False,
        input_scale=env.observation_scale,
    )
    evaluation_steps = [*range(0, TRAIN_STEPS, EVALUATION_INTERVAL), TRAIN_STEPS]
    returns = []

    def evaluate(step):
        if step in evaluation_steps:
            result = evaluate_policy(
                ContinuousCartPole, agent.actor.act, EVALUATION_SEEDS
            )
            returns.append(result["returns"])

    evaluate(0)
    actor = train_with_replay(
        env,
        agent,
        seed=SEED,
        steps=TRAIN_STEPS,
        batch_size=BATCH_SIZE,
        replay_capacity=REPLAY_CAPACITY,
        action_fn=agent.actor.sample_action,
        on_step=evaluate,
    )
    save_experiment_curve(
        OUTPUT_DIR,
        "evaluation",
        evaluation_steps,
        {"SAC": np.mean(returns, axis=1)},
        xlabel="Training environment steps",
        ylabel="Mean deterministic episode return",
        title="SAC on continuous CartPole",
    )
    counts = {
        "method": "SAC",
        "environment_steps": TRAIN_STEPS,
        "critic_batches": agent.critic_batches,
        "critic_network_updates": agent.critic_batches * len(agent.critics),
        "actor_updates": agent.actor_updates,
    }
    with (OUTPUT_DIR / "updates.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(counts))
        writer.writeheader()
        writer.writerow(counts)

    final_returns = returns[-1]
    save_cartpole_trajectory(OUTPUT_DIR, env, actor, EVALUATION_SEEDS, final_returns)
    full_scores = np.count_nonzero(final_returns == env.default_max_episode_steps)
    print(
        f"SAC final mean return {final_returns.mean():.2f}, "
        f"{full_scores}/{len(final_returns)} full-score episodes."
    )
    if TARGET_ENTROPY is not None:
        print(f"SAC final temperature {agent.temperature:.4f}.")
    print(OUTPUT_DIR)
    return OUTPUT_DIR


if __name__ == "__main__":
    main()
