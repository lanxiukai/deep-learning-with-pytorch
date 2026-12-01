"""Train DQN on CartPole-v1 with uniform replay and a target network."""

import numpy as np
import torch
from tqdm import tqdm

from dl_utils.deep_rl.dqn import make_target, train_dqn_phase
from dl_utils.deep_rl.environments import CartPole
from dl_utils.deep_rl.experiment_support import (
    evaluate_policy,
    greedy_discrete,
    load_checkpoint,
    save_checkpoint,
)
from dl_utils.deep_rl.networks import DiscreteQ
from dl_utils.deep_rl.sampling import ReplayBuffer
from dl_utils.filesystem.project_root import infer_project_root
from dl_utils.training.experiment_reporting import create_run, save_report, write_json

PROJECT_ROOT = infer_project_root()
OUTPUT_DIR = PROJECT_ROOT / "output/rl/deep_rl/dqn"
SEEDS = (7, 19)
TRAIN_STEPS = 6000
RESUME_STEPS = 128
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
EVALUATION_EPISODES = 10


def new_objects():
    online = DiscreteQ(CartPole.observation_dim, CartPole.num_actions, HIDDEN_DIM)
    models = {"online": online, "target": make_target(online)}
    optimizers = {"q": torch.optim.Adam(online.parameters(), lr=LEARNING_RATE)}
    replay = ReplayBuffer(REPLAY_CAPACITY, CartPole.observation_dim)
    return models, optimizers, replay


def main():
    torch.set_num_threads(1)
    output = create_run(
        OUTPUT_DIR,
        {
            "environment": CartPole.env_id,
            "seeds": SEEDS,
            "train_steps": TRAIN_STEPS,
            "resume_steps": RESUME_STEPS,
            "max_episode_steps": MAX_EPISODE_STEPS,
            "hidden_dim": HIDDEN_DIM,
            "gamma": GAMMA,
            "lr": LEARNING_RATE,
            "batch_size": BATCH_SIZE,
            "capacity": REPLAY_CAPACITY,
            "warmup": WARMUP,
            "update_every": UPDATE_EVERY,
            "target_interval_updates": TARGET_INTERVAL,
            "epsilon_decay_steps": EPSILON_DECAY_STEPS,
            "evaluation_episodes": EVALUATION_EPISODES,
        },
        project_root=PROJECT_ROOT,
    )

    def factory():
        return CartPole(max_episode_steps=MAX_EPISODE_STEPS)

    records, scores = [], []
    for seed in tqdm(SEEDS, desc="DQN", unit="run"):
        torch.manual_seed(seed)
        rngs = {
            "actions": np.random.default_rng(seed + 1000),
            "replay": np.random.default_rng(seed + 2000),
        }
        models, optimizers, replay = new_objects()
        eval_seeds = np.arange(EVALUATION_EPISODES) + 900000 + 100 * seed
        initial = evaluate_policy(
            factory, greedy_discrete(models["online"]), eval_seeds, gamma=GAMMA
        )
        counters = {
            "environment_steps": 0,
            "episodes": 0,
            "collector_cutoffs": 0,
            "updates": 0,
            "target_copies": 1,
        }
        run_dir = output / f"seed{seed}"
        run_dir.mkdir()
        training_returns, all_losses = [], []
        updates_before = 0
        for filename, steps in (
            ("training.pth", TRAIN_STEPS),
            ("final.pth", RESUME_STEPS),
        ):
            models["online"].train()
            updates_before = counters["updates"]
            episode_returns, losses = train_dqn_phase(
                factory,
                models["online"],
                models["target"],
                optimizers["q"],
                replay,
                rngs,
                counters,
                seed=seed,
                steps=steps,
                batch_size=BATCH_SIZE,
                gamma=GAMMA,
                warmup=WARMUP,
                update_every=UPDATE_EVERY,
                target_interval=TARGET_INTERVAL,
                epsilon_decay_steps=EPSILON_DECAY_STEPS,
            )
            training_returns.extend(episode_returns)
            all_losses.extend(losses)
            path = run_dir / filename
            save_checkpoint(
                path,
                models=models,
                optimizers=optimizers,
                replay=replay,
                rngs=rngs,
                counters=counters,
                boundary="update",
                extra={"seed": seed},
            )
            models, optimizers, replay = new_objects()
            state = load_checkpoint(
                path,
                models=models,
                optimizers=optimizers,
                replay=replay,
                rngs=rngs,
                boundary="update",
            )
            counters = state["counters"]

        final = evaluate_policy(
            factory,
            greedy_discrete(models["online"]),
            eval_seeds + 100000,
            gamma=GAMMA,
        )
        mean = float(final["returns"].mean())
        scores.append(mean)
        np.savez_compressed(
            run_dir / "records.npz",
            allow_pickle=False,
            training_returns=training_returns,
            losses=all_losses,
            **{f"initial_{k}": v for k, v in initial.items()},
            **{f"final_{k}": v for k, v in final.items()},
        )
        records.append(
            {
                "seed": seed,
                **counters,
                "resumed_updates": counters["updates"] - updates_before,
                "evaluation_steps": int(
                    initial["lengths"].sum() + final["lengths"].sum()
                ),
                "initial_mean": float(initial["returns"].mean()),
                "loaded_final_mean": mean,
            }
        )
    save_report(
        output,
        {"dqn": np.asarray(scores)[:, None]},
        steps=np.array([TRAIN_STEPS + RESUME_STEPS]),
        xlabel="Real training transitions",
        ylabel="Independent greedy episode return",
        title="DQN",
        name="evaluation",
    )
    write_json(output / "protocol.json", {"status": "complete", "records": records})
    print(output)
    return output


if __name__ == "__main__":
    main()
