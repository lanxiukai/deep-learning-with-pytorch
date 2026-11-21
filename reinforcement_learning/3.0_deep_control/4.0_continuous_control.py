"""Optional automatic-temperature SAC with retained DDPG/TD3 extensions.

Input: shared nonlinear 2D force task and asymmetric bounds. Output: real
transitions, independent loaded-policy evaluation, full boundary checkpoints,
costs and curves. CPU PyTorch; no dataset. Equal real-step budgets, not episodes.
Current reading: 7.4a SAC, ai-notebooks@a9023afa71ebca097dffabf786d770534a16848c.
DDPG/TD3 are map-only in 7.1 section6.1; the removed full tutorial remains
historically pinned at ai-notebooks@16ff2bc, 7.3d-ddpg-td3.md.
"""

import time
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from dl_utils.deep_rl.checkpointing import load_checkpoint, save_checkpoint
from dl_utils.deep_rl.continuous_training import train_continuous_step
from dl_utils.deep_rl.environments import ContinuousControl
from dl_utils.deep_rl.evaluation import deterministic_continuous, evaluate_policy
from dl_utils.deep_rl.networks import (
    DeterministicActor,
    EntropyTemperature,
    QNetwork,
    SquashedGaussianActor,
    TwinQ,
)
from dl_utils.deep_rl.replay import ReplayBuffer
from dl_utils.deep_rl.targets import (
    make_target,
)
from dl_utils.filesystem.project_root import infer_project_root
from dl_utils.training.experiment_reporting import create_run, save_report, write_json

PROJECT_ROOT = infer_project_root()
OUTPUT_DIR = PROJECT_ROOT / "output/rl/deep_rl/continuous_control"
EXTENSION_METHODS = ("ddpg", "td3")
# Add selected EXTENSION_METHODS entries to METHODS to run retained mechanisms.
METHODS = ("sac",)
SEEDS = (7, 19)
REAL_STEPS = 6000
RESUME_STEPS = 120
HORIZON = 60
HIDDEN_DIM = 64
GAMMA = 0.98
TAU = 0.01
ACTOR_LR = 3e-4
CRITIC_LR = 1e-3
TEMPERATURE_LR = 3e-4
INITIAL_ALPHA = 0.2
BATCH_SIZE = 64
WARMUP = 256
REPLAY_CAPACITY = 10000
POLICY_DELAY = 2  # Critic/learner update count, never the environment clock.
BEHAVIOR_NOISE = 0.15  # Fraction of each action half-range.
TARGET_NOISE = 0.2
TARGET_NOISE_CLIP = 0.5
RECORD_EVERY = 60
EVALUATION_EPISODES = 10
THEORY_REF = "a9023afa71ebca097dffabf786d770534a16848c"
HISTORICAL_EXTENSION_REF = "16ff2bc193f898af62d9cc438a9a2a17cc1bb4bc"


def new_objects(method, env):
    actor = (
        SquashedGaussianActor(4, env.action_low, env.action_high, HIDDEN_DIM)
        if method == "sac"
        else DeterministicActor(4, env.action_low, env.action_high, HIDDEN_DIM)
    )
    critic = QNetwork(4, 2, HIDDEN_DIM) if method == "ddpg" else TwinQ(4, 2, HIDDEN_DIM)
    models = {"actor": actor, "critic": critic, "target_critic": make_target(critic)}
    optimizers = {
        "actor": torch.optim.Adam(actor.parameters(), lr=ACTOR_LR),
        "critic": torch.optim.Adam(critic.parameters(), lr=CRITIC_LR),
    }
    if method == "sac":
        temperature = EntropyTemperature(INITIAL_ALPHA)
        models["temperature"] = temperature
        optimizers["temperature"] = torch.optim.Adam(
            temperature.parameters(), lr=TEMPERATURE_LR
        )
    else:
        models["target_actor"] = make_target(actor)
    replay = ReplayBuffer(REPLAY_CAPACITY, 4, 2)
    return models, optimizers, replay


def main():
    torch.set_num_threads(1)
    factory = lambda: ContinuousControl(HORIZON)
    task = factory()
    # H_env = H_normalized + sum(log scale); use matching env-density target.
    target_entropy = -task.action_dim + float(
        np.log((task.action_high - task.action_low) / 2).sum()
    )
    output = create_run(
        OUTPUT_DIR,
        {
            "theory_ref": THEORY_REF,
            "theory": "7.4a SAC (Optional); DDPG/TD3 are retained map-only extensions",
            "available_extension_methods": EXTENSION_METHODS,
            "historical_extension_ref": HISTORICAL_EXTENSION_REF,
            "methods": METHODS,
            "seeds": SEEDS,
            "real_steps": REAL_STEPS,
            "resume_steps": RESUME_STEPS,
            "horizon": HORIZON,
            "hidden_dim": HIDDEN_DIM,
            "gamma": GAMMA,
            "tau": TAU,
            "actor_lr": ACTOR_LR,
            "critic_lr": CRITIC_LR,
            "temperature_lr": TEMPERATURE_LR,
            "initial_alpha": INITIAL_ALPHA,
            "batch_size": BATCH_SIZE,
            "warmup": WARMUP,
            "capacity": REPLAY_CAPACITY,
            "policy_delay_critic_updates": POLICY_DELAY,
            "behavior_noise_half_range": BEHAVIOR_NOISE,
            "target_noise_half_range": TARGET_NOISE,
            "target_noise_clip_half_range": TARGET_NOISE_CLIP,
            "action_low": task.action_low,
            "action_high": task.action_high,
            "target_entropy_env": target_entropy,
            "target_entropy_normalized": -task.action_dim,
            "temperature_loss": "-exp(log_alpha)*(detached_logp_env+target_entropy_env)",
            "evaluation_episodes": EVALUATION_EPISODES,
            "record_every": RECORD_EVERY,
        },
        sources=[
            Path(__file__).resolve().relative_to(PROJECT_ROOT),
            Path("dl_utils/deep_rl/continuous_training.py"),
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
    curves, scores, records = {}, {}, []
    for method in METHODS:
        curves[method], scores[method] = [], []
        for seed in SEEDS:
            started = time.perf_counter()
            torch.manual_seed(seed)
            behavior_rng, replay_rng = (
                np.random.default_rng(seed + 4000),
                np.random.default_rng(seed + 5000),
            )
            rngs = {"behavior": behavior_rng, "replay": replay_rng}
            models, optimizers, replay = new_objects(method, task)
            actor, critic, target_critic = (
                models["actor"],
                models["critic"],
                models["target_critic"],
            )
            initial = evaluate_policy(
                factory,
                deterministic_continuous(actor, gaussian=method == "sac"),
                np.arange(EVALUATION_EPISODES) + 600000 + seed * 100,
            )
            actor.train()
            env = factory()
            observation = env.reset(seed * 100000)
            counters = {
                "environment_steps": 0,
                "updates": 0,
                "actor_updates": 0,
                "temperature_updates": 0,
                "target_updates": 0,
                "resets": 1,
                "episodes": 0,
                "collector_cutoffs": 0,
            }
            run_dir = output / f"{method}_seed{seed}"
            run_dir.mkdir()
            transitions = {
                key: []
                for key in (
                    "obs",
                    "actions",
                    "rewards",
                    "next_obs",
                    "terminated",
                    "truncated",
                    "environment_truncated",
                    "collector_cutoff",
                )
            }
            losses, updates_at_restore = [], 0
            low, high = (
                torch.as_tensor(task.action_low),
                torch.as_tensor(task.action_high),
            )
            scale = (high - low) / 2
            for _ in tqdm(
                range(REAL_STEPS + RESUME_STEPS),
                desc=f"{method} seed={seed}",
                unit="step",
            ):
                env, observation = train_continuous_step(
                    env,
                    observation,
                    method,
                    actor,
                    critic,
                    target_critic,
                    models,
                    optimizers,
                    replay,
                    behavior_rng,
                    replay_rng,
                    counters,
                    transitions,
                    losses,
                    low,
                    high,
                    scale,
                    target_entropy,
                    task,
                    factory,
                    seed,
                    batch_size=BATCH_SIZE,
                    behavior_noise=BEHAVIOR_NOISE,
                    gamma=GAMMA,
                    policy_delay=POLICY_DELAY,
                    real_steps=REAL_STEPS,
                    resume_steps=RESUME_STEPS,
                    target_noise=TARGET_NOISE,
                    target_noise_clip=TARGET_NOISE_CLIP,
                    tau=TAU,
                    warmup=WARMUP,
                )
                if counters["environment_steps"] == REAL_STEPS:
                    save_checkpoint(
                        run_dir / "training.pth",
                        models=models,
                        optimizers=optimizers,
                        counters=counters,
                        boundary="update",
                        rngs=rngs,
                        replay=replay,
                        extra={
                            "method": method,
                            "seed": seed,
                            "target_entropy_env": target_entropy,
                        },
                    )
                    models, optimizers, replay = new_objects(method, task)
                    restored = load_checkpoint(
                        run_dir / "training.pth",
                        models=models,
                        optimizers=optimizers,
                        boundary="update",
                        rngs=rngs,
                        replay=replay,
                    )
                    counters = restored["counters"]
                    actor, critic, target_critic = (
                        models["actor"],
                        models["critic"],
                        models["target_critic"],
                    )
                    updates_at_restore = counters["updates"]
                    env = factory()
                    observation = env.reset(seed * 100000 + counters["resets"])
                    counters["resets"] += 1
            save_checkpoint(
                run_dir / "final.pth",
                models=models,
                optimizers=optimizers,
                counters=counters,
                boundary="update",
                rngs=rngs,
                replay=replay,
                extra={
                    "method": method,
                    "seed": seed,
                    "target_entropy_env": target_entropy,
                },
            )
            models, optimizers, replay = new_objects(method, task)
            load_checkpoint(
                run_dir / "final.pth",
                models=models,
                optimizers=optimizers,
                boundary="update",
                rngs=rngs,
                replay=replay,
            )
            actor = models["actor"]
            final = evaluate_policy(
                factory,
                deterministic_continuous(actor, gaussian=method == "sac"),
                np.arange(EVALUATION_EPISODES) + 700000 + seed * 100,
            )
            expert = evaluate_policy(
                factory,
                task.expert,
                np.arange(EVALUATION_EPISODES) + 800000 + seed * 100,
            )
            rewards = np.asarray(transitions["rewards"])
            curves[method].append(rewards.reshape(-1, RECORD_EVERY).mean(axis=1))
            scores[method].append([float(final["returns"].mean())])
            np.savez_compressed(
                run_dir / "records.npz",
                allow_pickle=False,
                **{k: np.asarray(v) for k, v in transitions.items()},
                losses=np.asarray(losses),
                **{f"initial_{k}": v for k, v in initial.items()},
                **{f"final_{k}": v for k, v in final.items()},
                **{f"expert_{k}": v for k, v in expert.items()},
            )
            records.append(
                {
                    "method": method,
                    "seed": seed,
                    **counters,
                    "resumed_updates": counters["updates"] - updates_at_restore,
                    "evaluation_steps": int(
                        initial["lengths"].sum()
                        + final["lengths"].sum()
                        + expert["lengths"].sum()
                    ),
                    "initial_mean": float(initial["returns"].mean()),
                    "loaded_final_mean": float(final["returns"].mean()),
                    "expert_mean": float(expert["returns"].mean()),
                    "seconds": time.perf_counter() - started,
                }
            )
            print(records[-1], flush=True)
    save_report(
        output,
        {k: np.asarray(v) for k, v in curves.items()},
        steps=np.arange(RECORD_EVERY, REAL_STEPS + RESUME_STEPS + 1, RECORD_EVERY),
        xlabel="Real training transitions",
        ylabel="Mean reward per transition in disjoint windows",
        title="Continuous control at equal real-data budgets",
        name="training",
    )
    save_report(
        output,
        {k: np.asarray(v) for k, v in scores.items()},
        steps=np.array([REAL_STEPS + RESUME_STEPS]),
        xlabel="Real training transitions including resumed phase",
        ylabel="Independent post-load deterministic reward prefix",
        title="Selected continuous controllers: all training seeds",
        name="evaluation",
    )
    write_json(
        output / "protocol.json",
        {
            "status": "complete",
            "theory_ref": THEORY_REF,
            "torch": torch.__version__,
            "records": records,
            "evaluation": "DDPG/TD3 without noise; SAC tanh of Gaussian mean parameter (not transformed expectation); external cutoffs report observed finite reward prefix",
            "resumption": "Learner-update boundary, full replay/optimizer/temperature/RNG/counters restored; new explicitly seeded environment reset",
            "seed_recipe": "torch=seed; behavior=seed+4000; replay=seed+5000; reset=seed*100000+reset_count; initial/final/expert evaluation=600000/700000/800000+100*seed+episode",
            "entropy_convention": "Joint environment-unit log density; normalized target -A translated by sum log(action half-range)",
            "temperature_version": "Detached pre-actor-update sample; exact exp(log_alpha) multiplier loss",
        },
    )
    print(output)
    return output


if __name__ == "__main__":
    main()
