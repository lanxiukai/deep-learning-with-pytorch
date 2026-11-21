"""DQN/Double DQN mainline with explicitly selectable retained extensions.

Input: finite-horizon DiscreteBalance and constants below. Output: real learning
curves, initial/post-load independent evaluations, replay/checkpoints and costs.
CPU PyTorch; no data download. Resume only at declared episode boundaries.
Current reading: 7.3a, ai-notebooks@a9023afa71ebca097dffabf786d770534a16848c.
Dueling/PER remain code extensions, mapped in current 7.1 section6.1. Their
removed tutorial sections are pinned historically at ai-notebooks@16ff2bc,
7.3a sections3.2-3.3.
"""

import time
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from dl_utils.deep_rl.checkpointing import load_checkpoint, save_checkpoint
from dl_utils.deep_rl.discrete_training import train_dqn_episode
from dl_utils.deep_rl.environments import DiscreteBalance
from dl_utils.deep_rl.evaluation import evaluate_policy, greedy_discrete
from dl_utils.deep_rl.networks import DiscreteQ
from dl_utils.deep_rl.replay import ReplayBuffer
from dl_utils.deep_rl.targets import make_target
from dl_utils.filesystem.project_root import infer_project_root
from dl_utils.training.experiment_reporting import create_run, save_report, write_json

PROJECT_ROOT = infer_project_root()
OUTPUT_DIR = PROJECT_ROOT / "output/rl/deep_rl/dqn"
SEEDS = (7, 19)
NUM_EPISODES = 100
RESUME_EPISODES = 2
HORIZON = 80
HIDDEN_DIM = 64
GAMMA = 0.98
LEARNING_RATE = 1e-3
BATCH_SIZE = 64
REPLAY_CAPACITY = 10000
WARMUP = 256
UPDATE_EVERY = 2
TARGET_INTERVAL = 100  # Learner updates, including resumed updates.
EPSILON_DECAY_EPISODES = 60
EVALUATION_EPISODES = 10
THEORY_REF = "a9023afa71ebca097dffabf786d770534a16848c"
HISTORICAL_EXTENSION_REF = "16ff2bc193f898af62d9cc438a9a2a17cc1bb4bc"
EXTENSION_VARIANTS = {
    "dueling_ddqn": {"double": True, "dueling": True, "per": False},
    "per_ddqn": {"double": True, "dueling": False, "per": True},
    "dueling_per_ddqn": {"double": True, "dueling": True, "per": True},
}
# Add selected EXTENSION_VARIANTS entries here to run retained mechanisms.
VARIANTS = {
    "dqn": {"double": False, "dueling": False, "per": False},
    "ddqn": {"double": True, "dueling": False, "per": False},
}


def new_objects(flags):
    online = DiscreteQ(3, 3, HIDDEN_DIM, dueling=flags["dueling"])
    target = make_target(online)
    optimizer = torch.optim.Adam(online.parameters(), lr=LEARNING_RATE)
    replay = ReplayBuffer(REPLAY_CAPACITY, 3, discrete=True, prioritized=flags["per"])
    return online, target, optimizer, replay


def main():
    torch.set_num_threads(1)
    output = create_run(
        OUTPUT_DIR,
        {
            "theory_ref": THEORY_REF,
            "theory": "7.3a DQN/DDQN mainline; retained extensions are map-only in 7.1 section6.1",
            "available_extension_variants": EXTENSION_VARIANTS,
            "historical_extension_ref": HISTORICAL_EXTENSION_REF,
            "seeds": SEEDS,
            "episodes": NUM_EPISODES,
            "resume_episodes": RESUME_EPISODES,
            "horizon": HORIZON,
            "hidden_dim": HIDDEN_DIM,
            "gamma": GAMMA,
            "lr": LEARNING_RATE,
            "batch_size": BATCH_SIZE,
            "capacity": REPLAY_CAPACITY,
            "warmup": WARMUP,
            "update_every": UPDATE_EVERY,
            "target_interval_updates": TARGET_INTERVAL,
            "epsilon_decay_episodes": EPSILON_DECAY_EPISODES,
            "variants": VARIANTS,
            "evaluation_episodes": EVALUATION_EPISODES,
            "PER": {
                "alpha": 0.6,
                "beta": "linear .4 to1 over training episodes",
                "weights": "normalized by replay-global maximum",
            },
        },
        sources=[
            Path(__file__).resolve().relative_to(PROJECT_ROOT),
            Path("dl_utils/deep_rl/discrete_training.py"),
            Path("dl_utils/deep_rl/evaluation.py"),
            Path("dl_utils/deep_rl/networks.py"),
            Path("dl_utils/deep_rl/__init__.py"),
            Path("dl_utils/deep_rl/environments.py"),
            Path("dl_utils/deep_rl/targets.py"),
            Path("dl_utils/deep_rl/recurrent.py"),
            Path("dl_utils/deep_rl/checkpointing.py"),
            Path("dl_utils/deep_rl/replay.py"),
            Path("dl_utils/deep_rl/distributional.py"),
            Path("dl_utils/training/experiment_reporting.py"),
            Path("dl_utils/filesystem/directories.py"),
        ],
        project_root=PROJECT_ROOT,
    )
    histories, final_scores, initial_scores, records = {}, {}, {}, []
    for label, flags in VARIANTS.items():
        histories[label], final_scores[label], initial_scores[label] = [], [], []
        for seed in SEEDS:
            started = time.perf_counter()
            torch.manual_seed(seed)
            action_rng, replay_rng = (
                np.random.default_rng(seed + 1000),
                np.random.default_rng(seed + 2000),
            )
            rngs = {"actions": action_rng, "replay": replay_rng}
            online, target, optimizer, replay = new_objects(flags)
            env_factory = lambda: DiscreteBalance(HORIZON)
            evaluation_seeds = np.arange(EVALUATION_EPISODES) + 900000 + seed * 100
            initial = evaluate_policy(
                env_factory, greedy_discrete(online), evaluation_seeds, gamma=GAMMA
            )
            online.train()
            counters = {
                "episodes": 0,
                "environment_steps": 0,
                "updates": 0,
                "target_copies": 1,
            }
            returns, losses, resumed_updates = [], [], 0
            run_dir = output / f"{label}_seed{seed}"
            run_dir.mkdir()
            for episode in tqdm(
                range(NUM_EPISODES + RESUME_EPISODES),
                desc=f"DQN seed={seed}",
                unit="episode",
            ):
                resumed_updates = train_dqn_episode(
                    env_factory,
                    seed,
                    episode,
                    flags,
                    online,
                    target,
                    optimizer,
                    replay,
                    action_rng,
                    replay_rng,
                    counters,
                    returns,
                    losses,
                    resumed_updates,
                    batch_size=BATCH_SIZE,
                    epsilon_decay_episodes=EPSILON_DECAY_EPISODES,
                    gamma=GAMMA,
                    num_episodes=NUM_EPISODES,
                    target_interval=TARGET_INTERVAL,
                    update_every=UPDATE_EVERY,
                    warmup=WARMUP,
                )
                if counters["episodes"] == NUM_EPISODES:
                    save_checkpoint(
                        run_dir / "training.pth",
                        models={"online": online, "target": target},
                        optimizers={"q": optimizer},
                        counters=counters,
                        boundary="episode",
                        rngs=rngs,
                        replay=replay,
                        extra={"variant": flags, "seed": seed},
                    )
                    # Fresh objects prove restoration, then the loop performs real updates.
                    online, target, optimizer, replay = new_objects(flags)
                    restored = load_checkpoint(
                        run_dir / "training.pth",
                        models={"online": online, "target": target},
                        optimizers={"q": optimizer},
                        boundary="episode",
                        rngs=rngs,
                        replay=replay,
                    )
                    counters = restored["counters"]
            save_checkpoint(
                run_dir / "final.pth",
                models={"online": online, "target": target},
                optimizers={"q": optimizer},
                counters=counters,
                boundary="episode",
                rngs=rngs,
                replay=replay,
                extra={"variant": flags, "seed": seed},
            )
            online, target, optimizer, replay = new_objects(flags)
            load_checkpoint(
                run_dir / "final.pth",
                models={"online": online, "target": target},
                optimizers={"q": optimizer},
                boundary="episode",
                rngs=rngs,
                replay=replay,
            )
            final = evaluate_policy(
                env_factory,
                greedy_discrete(online),
                evaluation_seeds + 100000,
                gamma=GAMMA,
            )
            histories[label].append(returns)
            initial_scores[label].append([float(initial["returns"].mean())])
            final_scores[label].append([float(final["returns"].mean())])
            np.savez_compressed(
                run_dir / "records.npz",
                allow_pickle=False,
                training_returns=returns,
                losses=losses,
                **{f"initial_{k}": v for k, v in initial.items()},
                **{f"final_{k}": v for k, v in final.items()},
            )
            records.append(
                {
                    "variant": label,
                    "seed": seed,
                    **counters,
                    "resumed_updates": resumed_updates,
                    "evaluation_steps": int(
                        initial["lengths"].sum() + final["lengths"].sum()
                    ),
                    "seconds": time.perf_counter() - started,
                    "initial_mean": float(initial["returns"].mean()),
                    "loaded_final_mean": float(final["returns"].mean()),
                }
            )
            print(records[-1], flush=True)
    save_report(
        output,
        {k: np.asarray(v) for k, v in histories.items()},
        steps=np.arange(1, NUM_EPISODES + RESUME_EPISODES + 1),
        xlabel="Completed training episodes",
        ylabel="Realized training reward",
        title="Selected DQN comparisons on finite-horizon balance",
        name="training",
    )
    save_report(
        output,
        {k: np.asarray(v) for k, v in final_scores.items()},
        steps=np.array([NUM_EPISODES + RESUME_EPISODES]),
        xlabel="Fixed episode budget including resumed phase",
        ylabel="Independent post-load greedy reward",
        title="DQN: all training seeds retained",
        name="evaluation",
    )
    write_json(
        output / "protocol.json",
        {
            "status": "complete",
            "theory_ref": THEORY_REF,
            "torch": torch.__version__,
            "records": records,
            "initial_scores": initial_scores,
            "resume_boundary": "episode; fresh explicitly seeded reset",
            "seed_recipe": {
                "torch_initialization": "seed",
                "actions": "seed+1000",
                "replay": "seed+2000",
                "environment": "seed*10000+episode",
                "initial_evaluation": "900000+100*seed+episode",
                "final_evaluation": "1000000+100*seed+episode",
            },
            "interpretation": "Independent trained seeds; evaluation episodes aggregate within seed; no general ranking claim.",
        },
    )
    print(output)
    return output


if __name__ == "__main__":
    main()
