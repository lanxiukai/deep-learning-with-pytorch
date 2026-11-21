"""Bounded Gaussian BC on the frozen expert trajectories shared with PPO-GAIL.

Train-only normalization is stored inside the policy. Save/load and make real
resumed offline updates, then evaluate in independent physical environments.
Prerequisite: run 2.0_prepare_expert.py; no expert queries during optimization.
Current BC reading: 7.4b section1, ai-notebooks
a9023afa71ebca097dffabf786d770534a16848c. This independent expert-only baseline
is separate from the same-log BC/IQL comparison in 1.1_offline_comparison.py.
"""

import time
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from dl_utils.deep_rl.checkpointing import load_checkpoint, save_checkpoint
from dl_utils.deep_rl.environments import ContinuousControl
from dl_utils.deep_rl.evaluation import deterministic_continuous, evaluate_policy
from dl_utils.filesystem.project_root import infer_project_root
from dl_utils.policy_learning.checkpointing import load_gaussian_policy
from dl_utils.policy_learning.dataset_io import load_dataset
from dl_utils.policy_learning.datasets import dataset_policy_config
from dl_utils.policy_learning.imitation_training import train_bc_update
from dl_utils.policy_learning.normalized_policies import NormalizedGaussianPolicy
from dl_utils.training.experiment_reporting import create_run, save_report, write_json

PROJECT_ROOT = infer_project_root()
DATA_DIR = PROJECT_ROOT / "data/reinforcement_learning/expert_control_v1"
OUTPUT_DIR = PROJECT_ROOT / "output/rl/imitation_learning/bc"
SEEDS = (7, 19)
NUM_UPDATES = 600
RESUME_UPDATES = 20
BATCH_SIZE = 128
HIDDEN_DIM = 64
LEARNING_RATE = 1e-3
EVALUATION_EPISODES = 10
THEORY_REF = "a9023afa71ebca097dffabf786d770534a16848c"


def main():
    torch.set_num_threads(1)
    dataset = load_dataset(DATA_DIR)
    config = dataset_policy_config(dataset, hidden_dim=HIDDEN_DIM)
    output = create_run(
        OUTPUT_DIR,
        {
            "theory_ref": THEORY_REF,
            "theory": "7.4b section1 independent BC; retained expert-only comparison",
            "dataset": str(DATA_DIR.relative_to(PROJECT_ROOT))
            if DATA_DIR.is_relative_to(PROJECT_ROOT)
            else "externally supplied frozen expert dataset",
            "seeds": SEEDS,
            "updates": NUM_UPDATES,
            "resume_updates": RESUME_UPDATES,
            "batch_size": BATCH_SIZE,
            "lr": LEARNING_RATE,
            "policy_config": config,
            "split_counts": dataset.metadata["split_counts"],
            "normalization_source": "fixed expert training trajectories only",
            "density_boundary": "inverse-tanh inputs clamped at1e-6 for exactly clipped recorded actions",
            "evaluation_episodes": EVALUATION_EPISODES,
        },
        sources=[
            Path(__file__).resolve().relative_to(PROJECT_ROOT),
            Path("dl_utils/policy_learning/imitation_training.py"),
            Path("dl_utils/deep_rl/evaluation.py"),
            Path("dl_utils/deep_rl/networks.py"),
            Path("dl_utils/deep_rl/__init__.py"),
            Path("dl_utils/deep_rl/environments.py"),
            Path("dl_utils/deep_rl/targets.py"),
            Path("dl_utils/deep_rl/recurrent.py"),
            Path("dl_utils/deep_rl/checkpointing.py"),
            Path("dl_utils/deep_rl/replay.py"),
            Path("dl_utils/deep_rl/distributional.py"),
            Path("dl_utils/policy_learning/datasets.py"),
            Path("dl_utils/policy_learning/dataset_io.py"),
            Path("dl_utils/policy_learning/normalized_policies.py"),
            Path("dl_utils/policy_learning/checkpointing.py"),
            Path("dl_utils/training/experiment_reporting.py"),
            Path("dl_utils/filesystem/directories.py"),
        ],
        project_root=PROJECT_ROOT,
        inputs=(DATA_DIR,),
    )
    losses, scores, records = [], [], []
    for seed in SEEDS:
        started = time.perf_counter()
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed + 6100)
        policy = NormalizedGaussianPolicy(**config)
        optimizer = torch.optim.Adam(policy.parameters(), lr=LEARNING_RATE)
        initial = evaluate_policy(
            ContinuousControl,
            deterministic_continuous(policy, gaussian=True),
            np.arange(EVALUATION_EPISODES) + 610000 + seed * 100,
        )
        policy.train()
        counters = {
            "updates": 0,
            "actor_updates": 0,
            "environment_steps": 0,
            "model_samples": 0,
        }
        run_dir = output / f"seed{seed}"
        run_dir.mkdir()
        history, seen = [], set()
        before_restore = 0
        for _ in tqdm(
            range(NUM_UPDATES + RESUME_UPDATES), desc=f"BC seed={seed}", unit="update"
        ):
            train_bc_update(
                dataset,
                policy,
                optimizer,
                rng,
                counters,
                history,
                seen,
                batch_size=BATCH_SIZE,
            )
            if counters["updates"] == NUM_UPDATES:
                save_checkpoint(
                    run_dir / "training.pth",
                    models={"actor": policy},
                    optimizers={"actor": optimizer},
                    counters=counters,
                    boundary="update",
                    rngs={"data": rng},
                    extra={"policy_config": config, "seed": seed},
                )
                policy = NormalizedGaussianPolicy(**config)
                optimizer = torch.optim.Adam(policy.parameters(), lr=LEARNING_RATE)
                state = load_checkpoint(
                    run_dir / "training.pth",
                    models={"actor": policy},
                    optimizers={"actor": optimizer},
                    boundary="update",
                    rngs={"data": rng},
                )
                counters = state["counters"]
                before_restore = counters["updates"]
        save_checkpoint(
            run_dir / "final.pth",
            models={"actor": policy},
            optimizers={"actor": optimizer},
            counters=counters,
            boundary="update",
            rngs={"data": rng},
            extra={"policy_config": config, "seed": seed},
        )
        loaded, _ = load_gaussian_policy(run_dir / "final.pth")
        final = evaluate_policy(
            ContinuousControl,
            deterministic_continuous(loaded, gaussian=True),
            np.arange(EVALUATION_EPISODES) + 710000 + seed * 100,
        )
        validation = dataset.arrays
        mask = validation["split"] == 1
        with torch.no_grad():
            validation_nll = float(
                -loaded.log_prob(
                    torch.tensor(validation["observations"][mask]),
                    torch.tensor(validation["actions"][mask]),
                ).mean()
            )
        losses.append(history)
        scores.append([float(final["returns"].mean())])
        np.savez_compressed(
            run_dir / "records.npz",
            allow_pickle=False,
            losses=history,
            **{f"initial_{k}": v for k, v in initial.items()},
            **{f"final_{k}": v for k, v in final.items()},
        )
        records.append(
            {
                "seed": seed,
                **counters,
                "resumed_updates": counters["updates"] - before_restore,
                "training_episode_ids": sorted(seen),
                "validation_nll": validation_nll,
                "initial_mean": float(initial["returns"].mean()),
                "loaded_final_mean": float(final["returns"].mean()),
                "evaluation_steps": int(
                    initial["lengths"].sum() + final["lengths"].sum()
                ),
                "seconds": time.perf_counter() - started,
            }
        )
        print(records[-1], flush=True)
    save_report(
        output,
        {"BC": np.asarray(losses)},
        steps=np.arange(1, NUM_UPDATES + RESUME_UPDATES + 1),
        xlabel="Offline actor updates",
        ylabel="Training Gaussian negative log likelihood",
        title="BC: fixed expert data only",
        name="training",
    )
    save_report(
        output,
        {"BC": np.asarray(scores)},
        steps=np.array([NUM_UPDATES + RESUME_UPDATES]),
        xlabel="Fixed offline update budget",
        ylabel="Independent post-load reward prefix",
        title="BC closed-loop physical evaluation",
        name="evaluation",
    )
    write_json(
        output / "protocol.json",
        {
            "status": "complete",
            "theory_ref": THEORY_REF,
            "torch": torch.__version__,
            "records": records,
            "expert_data": dataset.metadata,
            "seed_recipe": "torch=seed,data=seed+6100;independent initial/final env seeds610000/710000+100*seed+episode",
            "evaluation_feedback": "None: fixed final update budget, no evaluation data or rewards used in optimization",
            "checkpoint_actor": "models.actor; extra.policy_config contains all normalization and architecture state",
        },
    )
    print(output)
    return output


if __name__ == "__main__":
    main()
