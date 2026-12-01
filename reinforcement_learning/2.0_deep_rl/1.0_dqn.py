"""Train DQN on CartPole-v1 and visualize returns, TD losses, and a greedy episode."""

from functools import partial

import numpy as np
import torch

from dl_utils.deep_rl.dqn import train_dqn
from dl_utils.deep_rl.environments import CartPole
from dl_utils.deep_rl.experiment_support import (
    evaluate_policy,
    greedy_discrete,
    save_cartpole_trajectory,
)
from dl_utils.deep_rl.networks import DiscreteQ
from dl_utils.filesystem.directories import reset_dir
from dl_utils.filesystem.project_root import infer_project_root

PROJECT_ROOT = infer_project_root()
OUTPUT_DIR = PROJECT_ROOT / "output/rl/deep_rl/dqn"
SEED = 7
TRAIN_STEPS = 40000
MAX_EPISODE_STEPS = CartPole.default_max_episode_steps
HIDDEN_DIM = 64
GAMMA = 0.99
LEARNING_RATE = 1e-3
BATCH_SIZE = 64
REPLAY_CAPACITY = 50000
WARMUP = 256
UPDATE_EVERY = 2
TARGET_INTERVAL = 100  # Learner updates.
EPSILON_DECAY_STEPS = 15000
EVALUATION_INTERVAL = 1000  # Training environment steps.
EVALUATION_SEEDS = range(900_000, 900_100)  # Same held-out starts for every evaluation.


def main():
    from dl_utils.plot.curves import save_curve

    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    online = DiscreteQ(CartPole.observation_dim, CartPole.num_actions, HIDDEN_DIM)
    make_env = partial(CartPole, max_episode_steps=MAX_EPISODE_STEPS)
    evaluation_steps, episode_returns = [], []

    def record_score(step):
        if step % EVALUATION_INTERVAL == 0 or step == TRAIN_STEPS:
            result = evaluate_policy(
                make_env, greedy_discrete(online), EVALUATION_SEEDS
            )
            evaluation_steps.append(step)
            episode_returns.append(result["returns"])
            online.train()

    record_score(0)
    losses = train_dqn(
        make_env(),
        online,
        seed=SEED,
        steps=TRAIN_STEPS,
        learning_rate=LEARNING_RATE,
        replay_capacity=REPLAY_CAPACITY,
        batch_size=BATCH_SIZE,
        gamma=GAMMA,
        warmup=WARMUP,
        update_every=UPDATE_EVERY,
        target_interval=TARGET_INTERVAL,
        epsilon_decay_steps=EPSILON_DECAY_STEPS,
        on_step=record_score,
    )

    if PROJECT_ROOT.is_relative_to(OUTPUT_DIR.resolve()):
        raise ValueError("The experiment output must not contain the project root.")
    reset_dir(OUTPUT_DIR)
    save_curve(
        evaluation_steps,
        {"Mean greedy episode return": np.mean(episode_returns, axis=1).tolist()},
        OUTPUT_DIR / "evaluation.png",
        csv_path=OUTPUT_DIR / "evaluation.csv",
        xlabel="Training environment steps",
        ylabel="Mean greedy episode return",
        title=f"DQN on {CartPole.env_id} ({len(EVALUATION_SEEDS)} evaluation episodes)",
    )
    if losses:
        save_curve(
            range(1, len(losses) + 1),
            {"Batch TD loss": losses},
            OUTPUT_DIR / "loss.png",
            csv_path=OUTPUT_DIR / "loss.csv",
            xlabel="Optimizer update",
            ylabel="Batch TD loss (half mean squared error)",
            title=f"DQN training loss on {CartPole.env_id}",
        )
    final_returns = episode_returns[-1]
    save_cartpole_trajectory(
        OUTPUT_DIR, make_env(), online, EVALUATION_SEEDS, final_returns
    )
    full_scores = np.count_nonzero(final_returns == MAX_EPISODE_STEPS)
    print(
        f"Final greedy mean {final_returns.mean():.2f}, "
        f"{full_scores}/{len(final_returns)} episodes scored {MAX_EPISODE_STEPS}."
    )
    print(OUTPUT_DIR)
    return OUTPUT_DIR


if __name__ == "__main__":
    main()
