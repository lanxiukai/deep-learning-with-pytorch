"""Train DQN on CartPole-v1 and plot greedy episode returns and batch TD losses."""

from functools import partial

import torch
from tqdm import tqdm

from dl_utils.deep_rl.dqn import train_dqn
from dl_utils.deep_rl.environments import CartPole
from dl_utils.deep_rl.experiment_support import evaluate_policy, greedy_discrete
from dl_utils.deep_rl.networks import DiscreteQ
from dl_utils.filesystem.directories import reset_dir
from dl_utils.filesystem.project_root import infer_project_root

PROJECT_ROOT = infer_project_root()
OUTPUT_DIR = PROJECT_ROOT / "output/rl/deep_rl/dqn"
SEEDS = (7,)
TRAIN_STEPS = 6000
MAX_EPISODE_STEPS = CartPole.default_max_episode_steps
HIDDEN_DIM = 64
GAMMA = 0.98
LEARNING_RATE = 1e-3
BATCH_SIZE = 64
REPLAY_CAPACITY = 10000
WARMUP = 256
UPDATE_EVERY = 2
TARGET_INTERVAL = 100  # Learner updates.
EPSILON_DECAY_STEPS = 3600
EVALUATION_INTERVAL = 1000  # Training environment steps.
EVALUATION_SEEDS = range(900_000, 900_010)  # Same held-out starts for every evaluation.


def run_seed(seed, evaluation_steps):
    torch.manual_seed(seed)
    online = DiscreteQ(CartPole.observation_dim, CartPole.num_actions, HIDDEN_DIM)
    make_env = partial(CartPole, max_episode_steps=MAX_EPISODE_STEPS)
    scores = []

    def record_score(step):
        if step in evaluation_steps:
            result = evaluate_policy(
                make_env, greedy_discrete(online), EVALUATION_SEEDS
            )
            scores.append(float(result["returns"].mean()))
            online.train()

    record_score(0)
    losses = train_dqn(
        make_env(),
        online,
        seed=seed,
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
    return scores, losses


def main():
    from dl_utils.plot.curves import save_curve

    torch.set_num_threads(1)
    steps = [*range(0, TRAIN_STEPS, EVALUATION_INTERVAL), TRAIN_STEPS]
    evaluation_steps = set(steps)
    scores, losses = {}, {}
    for seed in tqdm(SEEDS, desc="DQN", unit="run"):
        label = f"Seed {seed}"
        scores[label], losses[label] = run_seed(seed, evaluation_steps)

    if PROJECT_ROOT.is_relative_to(OUTPUT_DIR.resolve()):
        raise ValueError("The experiment output must not contain the project root.")
    reset_dir(OUTPUT_DIR)
    save_curve(
        steps,
        scores,
        OUTPUT_DIR / "evaluation.png",
        csv_path=OUTPUT_DIR / "evaluation.csv",
        xlabel="Training environment steps",
        ylabel="Mean greedy episode return",
        title=f"DQN on {CartPole.env_id} ({len(EVALUATION_SEEDS)} evaluation episodes)",
    )
    # Warmup and update frequency give every seed the same number of updates.
    num_updates = len(next(iter(losses.values())))
    if num_updates:
        save_curve(
            range(1, num_updates + 1),
            losses,
            OUTPUT_DIR / "loss.png",
            csv_path=OUTPUT_DIR / "loss.csv",
            xlabel="Optimizer update",
            ylabel="Batch TD loss (half mean squared error)",
            title=f"DQN training loss on {CartPole.env_id}",
        )
    print(OUTPUT_DIR)
    return OUTPUT_DIR


if __name__ == "__main__":
    main()
