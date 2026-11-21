"""Optional BC/IQL comparison on one frozen mixed-quality transition log.

No environment transitions enter optimization. Physical action units, train-only
normalization and whole-trajectory splits match the prepared common data.
Save/reload/resume updates and independently evaluate loaded policies on CPU.
Prerequisite: 1.0_prepare_dataset.py. No environment-based checkpoint selection.
Current reading: 7.4b, ai-notebooks@a9023afa71ebca097dffabf786d770534a16848c.
CQL/offline SAC remain selectable code extensions, map-only in 7.1 section6.2;
their removed tutorial is historically pinned at ai-notebooks@16ff2bc,
7.4b-offline-rl.md. Every selected method uses the same log and transforms.
"""

import time
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from dl_utils.deep_rl.checkpointing import load_checkpoint, save_checkpoint
from dl_utils.deep_rl.environments import ContinuousControl
from dl_utils.deep_rl.evaluation import deterministic_continuous, evaluate_policy
from dl_utils.deep_rl.networks import EntropyTemperature, TwinQ, ValueNetwork
from dl_utils.deep_rl.targets import (
    make_target,
)
from dl_utils.filesystem.project_root import infer_project_root
from dl_utils.policy_learning.checkpointing import load_gaussian_policy
from dl_utils.policy_learning.dataset_io import load_dataset
from dl_utils.policy_learning.datasets import dataset_policy_config
from dl_utils.policy_learning.normalized_policies import NormalizedGaussianPolicy
from dl_utils.policy_learning.offline_training import train_offline_update
from dl_utils.training.experiment_reporting import create_run, save_report, write_json

PROJECT_ROOT = infer_project_root()
DATA_DIR = PROJECT_ROOT / "data/reinforcement_learning/mixed_control_v1"
OUTPUT_DIR = PROJECT_ROOT / "output/rl/offline_rl/comparison"
EXTENSION_METHODS = ("cql", "offline_sac")
# Add selected EXTENSION_METHODS entries to METHODS to run retained mechanisms.
METHODS = ("bc", "iql")
SEEDS = (7, 19)
NUM_UPDATES = 600
RESUME_UPDATES = 20
BATCH_SIZE = 128
HIDDEN_DIM = 64
GAMMA = 0.99
TAU = 0.005
LEARNING_RATE = 3e-4
EXPECTILE = 0.7
ADVANTAGE_INVERSE_TEMPERATURE = 3.0
MAXIMUM_WEIGHT = 100.0
CQL_COEFFICIENT = 1.0
CQL_TEMPERATURE = 1.0
CANDIDATES_PER_SOURCE = 8
INITIAL_ALPHA = 0.2
EVALUATION_EPISODES = 10
THEORY_REF = "a9023afa71ebca097dffabf786d770534a16848c"
HISTORICAL_EXTENSION_REF = "16ff2bc193f898af62d9cc438a9a2a17cc1bb4bc"


def new_objects(method, config):
    actor = NormalizedGaussianPolicy(**config)
    models: dict[str, torch.nn.Module] = {"actor": actor}
    optimizers = {"actor": torch.optim.Adam(actor.parameters(), lr=LEARNING_RATE)}
    if method != "bc":
        critic = TwinQ(4, 2, HIDDEN_DIM)
        models.update(critic=critic, target_critic=make_target(critic))
        optimizers["critic"] = torch.optim.Adam(critic.parameters(), lr=LEARNING_RATE)
        if method == "iql":
            value = ValueNetwork(4, HIDDEN_DIM)
            models["value"] = value
            optimizers["value"] = torch.optim.Adam(value.parameters(), lr=LEARNING_RATE)
        else:
            temperature = EntropyTemperature(INITIAL_ALPHA)
            models["temperature"] = temperature
            optimizers["temperature"] = torch.optim.Adam(
                temperature.parameters(), lr=LEARNING_RATE
            )
    return actor, models, optimizers


def main():
    torch.set_num_threads(1)
    dataset = load_dataset(DATA_DIR)
    config = dataset_policy_config(dataset, hidden_dim=HIDDEN_DIM)
    low, high = torch.tensor(config["action_low"]), torch.tensor(config["action_high"])
    uniform_log_density = -torch.log(high - low).sum()
    target_entropy = -2 + float(torch.log((high - low) / 2).sum())
    output = create_run(
        OUTPUT_DIR,
        {
            "theory_ref": THEORY_REF,
            "theory": "7.4b same-log BC/IQL (Optional); CQL/offline SAC are retained map-only extensions",
            "available_extension_methods": EXTENSION_METHODS,
            "historical_extension_ref": HISTORICAL_EXTENSION_REF,
            "dataset": str(DATA_DIR.relative_to(PROJECT_ROOT))
            if DATA_DIR.is_relative_to(PROJECT_ROOT)
            else "external frozen log",
            "methods": METHODS,
            "seeds": SEEDS,
            "updates": NUM_UPDATES,
            "resume_updates": RESUME_UPDATES,
            "batch_size": BATCH_SIZE,
            "gamma": GAMMA,
            "tau": TAU,
            "lr": LEARNING_RATE,
            "expectile": EXPECTILE,
            "advantage_inverse_temperature": ADVANTAGE_INVERSE_TEMPERATURE,
            "maximum_weight": MAXIMUM_WEIGHT,
            "cql_coefficient": CQL_COEFFICIENT,
            "cql_temperature": CQL_TEMPERATURE,
            "candidates_per_source": CANDIDATES_PER_SOURCE,
            "target_entropy_env": target_entropy,
            "policy_config": config,
            "split_counts": dataset.metadata["split_counts"],
            "evaluation_episodes": EVALUATION_EPISODES,
            "conservative_estimator": "Three equal full-support strata: uniform,current-policy,next-policy; own-source density; log(3*K) count correction; all candidate Q evaluated at CURRENT states",
        },
        sources=[
            Path(__file__).resolve().relative_to(PROJECT_ROOT),
            Path("dl_utils/policy_learning/offline_training.py"),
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
            Path("dl_utils/policy_learning/offline_losses.py"),
            Path("dl_utils/training/experiment_reporting.py"),
            Path("dl_utils/filesystem/directories.py"),
        ],
        project_root=PROJECT_ROOT,
        inputs=(DATA_DIR,),
    )
    curves, evaluations, records = {}, {}, []
    for method in METHODS:
        curves[method], evaluations[method] = [], []
        for seed in SEEDS:
            started = time.perf_counter()
            torch.manual_seed(seed)
            rng = np.random.default_rng(seed + 6200)
            actor, models, optimizers = new_objects(method, config)
            initial = evaluate_policy(
                ContinuousControl,
                deterministic_continuous(actor, gaussian=True),
                np.arange(EVALUATION_EPISODES) + 620000 + seed * 100,
            )
            actor.train()
            counters = {
                "updates": 0,
                "actor_updates": 0,
                "critic_updates": 0,
                "value_updates": 0,
                "temperature_updates": 0,
                "target_updates": 0,
                "environment_steps": 0,
                "model_samples": 0,
                "candidate_q_evaluations": 0,
            }
            run_dir = output / f"{method}_seed{seed}"
            run_dir.mkdir()
            history, diagnostics, seen = [], [], set()
            before_restore = 0

            def save_update_audit(name, arrays, *, directory=run_dir):
                np.savez_compressed(
                    directory / f"{name}_audit.npz", allow_pickle=False, **arrays
                )

            for _ in tqdm(
                range(NUM_UPDATES + RESUME_UPDATES),
                desc=f"{method} seed={seed}",
                unit="update",
            ):
                train_offline_update(
                    method,
                    dataset,
                    actor,
                    models,
                    optimizers,
                    rng,
                    counters,
                    diagnostics,
                    history,
                    seen,
                    low,
                    high,
                    target_entropy,
                    uniform_log_density,
                    advantage_inverse_temperature=ADVANTAGE_INVERSE_TEMPERATURE,
                    batch_size=BATCH_SIZE,
                    candidates_per_source=CANDIDATES_PER_SOURCE,
                    cql_coefficient=CQL_COEFFICIENT,
                    cql_temperature=CQL_TEMPERATURE,
                    expectile=EXPECTILE,
                    gamma=GAMMA,
                    maximum_weight=MAXIMUM_WEIGHT,
                    tau=TAU,
                    record_audit=save_update_audit,
                )
                if counters["updates"] == NUM_UPDATES:
                    save_checkpoint(
                        run_dir / "training.pth",
                        models=models,
                        optimizers=optimizers,
                        counters=counters,
                        boundary="update",
                        rngs={"data": rng},
                        extra={"policy_config": config, "method": method, "seed": seed},
                    )
                    actor, models, optimizers = new_objects(method, config)
                    restored = load_checkpoint(
                        run_dir / "training.pth",
                        models=models,
                        optimizers=optimizers,
                        boundary="update",
                        rngs={"data": rng},
                    )
                    counters = restored["counters"]
                    before_restore = counters["updates"]
            save_checkpoint(
                run_dir / "final.pth",
                models=models,
                optimizers=optimizers,
                counters=counters,
                boundary="update",
                rngs={"data": rng},
                extra={"policy_config": config, "method": method, "seed": seed},
            )
            loaded, _ = load_gaussian_policy(run_dir / "final.pth")
            final = evaluate_policy(
                ContinuousControl,
                deterministic_continuous(loaded, gaussian=True),
                np.arange(EVALUATION_EPISODES) + 720000 + seed * 100,
            )
            validation = dataset.arrays["split"] == 1
            with torch.no_grad():
                validation_nll = float(
                    -loaded.log_prob(
                        torch.tensor(dataset.arrays["observations"][validation]),
                        torch.tensor(dataset.arrays["actions"][validation]),
                    ).mean()
                )
            curves[method].append(history)
            evaluations[method].append([float(final["returns"].mean())])
            np.savez_compressed(
                run_dir / "records.npz",
                allow_pickle=False,
                actor_losses=history,
                diagnostics=np.asarray(diagnostics),
                **{f"initial_{k}": v for k, v in initial.items()},
                **{f"final_{k}": v for k, v in final.items()},
            )
            records.append(
                {
                    "method": method,
                    "seed": seed,
                    **counters,
                    "resumed_updates": counters["updates"] - before_restore,
                    "training_episode_ids": sorted(seen),
                    "initial_mean": float(initial["returns"].mean()),
                    "loaded_final_mean": float(final["returns"].mean()),
                    "validation_nll": validation_nll,
                    "evaluation_steps": int(
                        initial["lengths"].sum() + final["lengths"].sum()
                    ),
                    "seconds": time.perf_counter() - started,
                }
            )
            print(records[-1], flush=True)
    save_report(
        output,
        {k: np.asarray(v) for k, v in curves.items()},
        steps=np.arange(1, NUM_UPDATES + RESUME_UPDATES + 1),
        xlabel="Fixed-log learner updates",
        ylabel="Actor objective (different definitions by method)",
        title="Offline optimization diagnostics, not control scores",
        name="training",
    )
    save_report(
        output,
        {k: np.asarray(v) for k, v in evaluations.items()},
        steps=np.array([NUM_UPDATES + RESUME_UPDATES]),
        xlabel="Fixed offline update budget",
        ylabel="Independent post-load reward prefix",
        title="Same-log selected offline policies",
        name="evaluation",
    )
    write_json(
        output / "protocol.json",
        {
            "status": "complete",
            "theory_ref": THEORY_REF,
            "torch": torch.__version__,
            "records": records,
            "dataset": dataset.metadata,
            "seed_recipe": "torch=seed;trainbatch=seed+6200;independent initial/final eval620000/720000+100*seed+episode",
            "offline_information": "All optimization batches from frozen train split; validation labels diagnostic only; no environment feedback or data append",
            "conservative_vs_entropy": "Fixed CQL coefficient is separate from learned exp(log_alpha); all log densities in physical action units",
            "checkpoint_actor": "models.actor; extra.policy_config sufficient for standalone deployment",
        },
    )
    print(output)
    return output


if __name__ == "__main__":
    main()
