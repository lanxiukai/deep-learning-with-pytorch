"""Expert-positive GAIL with a full continuous PPO policy solver.

Collect current on-policy data, fit balanced discrimination, freeze softplus
proxy rewards/GAE, then optimize PPO. True task rewards are logged/evaluated,
never used for learning. Same fixed expert trajectories and capacity as BC.
CPU; prerequisite: 2.0_prepare_expert.py. Resume at PPO-update boundaries.
Retained extension: current 7.1 section6.2, ai-notebooks
a9023afa71ebca097dffabf786d770534a16848c, is a map-only pointer.
Historical pinned tutorial: 7.4a-imitation.md, ai-notebooks
16ff2bc193f898af62d9cc438a9a2a17cc1bb4bc; it is no longer a current tutorial.
"""

import time
from pathlib import Path

import numpy as np
import torch

from dl_utils.deep_rl.checkpointing import load_checkpoint, save_checkpoint
from dl_utils.deep_rl.environments import ContinuousControl
from dl_utils.deep_rl.evaluation import deterministic_continuous, evaluate_policy
from dl_utils.deep_rl.networks import ValueNetwork
from dl_utils.deep_rl.targets import gae, ppo_clipped_objective
from dl_utils.filesystem.project_root import infer_project_root
from dl_utils.policy_learning.datasets import load_dataset
from dl_utils.policy_learning.imitation import (
    Discriminator,
    discriminator_loss,
    gail_reward,
)
from dl_utils.policy_learning.normalized_policies import (
    NormalizedGaussianPolicy,
    dataset_policy_config,
    load_policy,
)
from dl_utils.training.experiment_reporting import create_run, save_report, write_json

PROJECT_ROOT = infer_project_root()
DATA_DIR = PROJECT_ROOT / "data/reinforcement_learning/expert_control_v1"
OUTPUT_DIR = PROJECT_ROOT / "output/reinforcement_learning/imitation_learning/gail"
SEEDS = (7, 19)
NUM_ROLLOUTS = 20
RESUME_ROLLOUTS = 2
ROLLOUT_STEPS = 128
DISCRIMINATOR_STEPS = 4
BATCH_SIZE = 128
PPO_EPOCHS = 4
MINIBATCH_SIZE = 64
HIDDEN_DIM = 64
GAMMA = 0.99
TRACE_DECAY = 0.95
CLIP_RATIO = 0.2
ACTOR_LR = 3e-4
VALUE_LR = 1e-3
DISCRIMINATOR_LR = 3e-4
ENTROPY_COEFFICIENT = 0.001
EVALUATION_EPISODES = 10
THEORY_REF = "a9023afa71ebca097dffabf786d770534a16848c"
HISTORICAL_THEORY_REF = "16ff2bc193f898af62d9cc438a9a2a17cc1bb4bc"


def new_objects(config):
    actor = NormalizedGaussianPolicy(**config)
    value, discriminator = ValueNetwork(4, HIDDEN_DIM), Discriminator(4, 2, HIDDEN_DIM)
    models = {"actor": actor, "value": value, "discriminator": discriminator}
    optimizers = {
        "actor": torch.optim.Adam(actor.parameters(), lr=ACTOR_LR),
        "value": torch.optim.Adam(value.parameters(), lr=VALUE_LR),
        "discriminator": torch.optim.Adam(
            discriminator.parameters(), lr=DISCRIMINATOR_LR
        ),
    }
    return actor, value, discriminator, models, optimizers


def main():
    if (
        min(
            NUM_ROLLOUTS,
            RESUME_ROLLOUTS,
            ROLLOUT_STEPS,
            DISCRIMINATOR_STEPS,
            PPO_EPOCHS,
            MINIBATCH_SIZE,
        )
        < 1
    ):
        raise ValueError(
            "Collection, discriminator, PPO and resume budgets must be positive."
        )
    torch.set_num_threads(1)
    dataset = load_dataset(DATA_DIR)
    config = dataset_policy_config(dataset, hidden_dim=HIDDEN_DIM)
    bias = (
        torch.tensor(config["action_high"]) + torch.tensor(config["action_low"])
    ) / 2
    scale = (
        torch.tensor(config["action_high"]) - torch.tensor(config["action_low"])
    ) / 2
    output = create_run(
        OUTPUT_DIR,
        {
            "theory_ref": THEORY_REF,
            "theory": "7.1 section6.2 map-only; retained GAIL extension",
            "historical_theory_ref": HISTORICAL_THEORY_REF,
            "historical_theory": "7.4a-imitation.md (removed current tutorial)",
            "dataset": str(DATA_DIR.relative_to(PROJECT_ROOT))
            if DATA_DIR.is_relative_to(PROJECT_ROOT)
            else "external fixed expert dataset",
            "seeds": SEEDS,
            "rollouts": NUM_ROLLOUTS,
            "resume_rollouts": RESUME_ROLLOUTS,
            "rollout_steps": ROLLOUT_STEPS,
            "discriminator_steps": DISCRIMINATOR_STEPS,
            "batch_size_each_source": BATCH_SIZE,
            "ppo_epochs": PPO_EPOCHS,
            "minibatch_size": MINIBATCH_SIZE,
            "policy_config": config,
            "gamma": GAMMA,
            "lambda": TRACE_DECAY,
            "clip_ratio": CLIP_RATIO,
            "actor_lr": ACTOR_LR,
            "value_lr": VALUE_LR,
            "discriminator_lr": DISCRIMINATOR_LR,
            "entropy_coefficient": ENTROPY_COEFFICIENT,
            "evaluation_episodes": EVALUATION_EPISODES,
            "labels": "expert=1,policy=0;reward=softplus(logit)",
            "initialization": "Random actor; no BC warm start",
            "surrogate": "Uniform collected transitions; conditional occupancy matching approximation, not exact discounted occupancy weights",
            "normalization": dataset.metadata["normalization"],
        },
        sources=[
            Path(__file__).resolve().relative_to(PROJECT_ROOT),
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
            Path("dl_utils/policy_learning/normalized_policies.py"),
            Path("dl_utils/policy_learning/imitation.py"),
            Path("dl_utils/training/experiment_reporting.py"),
        ],
        project_root=PROJECT_ROOT,
    )
    proxy_curves, true_curves, scores, records = [], [], [], []
    for seed in SEEDS:
        started = time.perf_counter()
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed + 6300)
        actor, value, discriminator, models, optimizers = new_objects(config)
        initial = evaluate_policy(
            ContinuousControl,
            deterministic_continuous(actor, gaussian=True),
            np.arange(EVALUATION_EPISODES) + 640000 + seed * 100,
        )
        actor.train()
        env = ContinuousControl()
        observation = env.reset(900000 + seed * 10000)
        counters = {
            "updates": 0,
            "actor_updates": 0,
            "value_updates": 0,
            "discriminator_updates": 0,
            "environment_steps": 0,
            "model_samples": 0,
            "resets": 1,
            "collector_cutoffs": 0,
        }
        run_dir = output / f"seed{seed}"
        run_dir.mkdir()
        rollouts, proxy_history, true_history, discriminator_history, seen = (
            [],
            [],
            [],
            [],
            set(),
        )
        before_restore = 0
        for rollout in range(NUM_ROLLOUTS + RESUME_ROLLOUTS):
            storage = {
                key: []
                for key in (
                    "observations",
                    "actions",
                    "next_observations",
                    "environment_rewards",
                    "terminated",
                    "truncated",
                    "old_log_prob",
                    "old_value",
                    "next_value",
                    "environment_truncated",
                    "collector_cutoff",
                )
            }
            for step in range(ROLLOUT_STEPS):
                with torch.no_grad():
                    obs_tensor = torch.tensor(observation)[None]
                    action = actor.sample(obs_tensor)[0]
                    # Re-evaluate with the SAME inverse-action convention used by PPO.
                    old_log_prob = float(actor.log_prob(obs_tensor, action).item())
                    old_value = float(value(actor.normalize(obs_tensor)).item())
                next_obs, environment_reward, terminated, environment_truncated, _ = (
                    env.step(action[0].numpy())
                )
                boundary = step == ROLLOUT_STEPS - 1 and rollout + 1 in (
                    NUM_ROLLOUTS,
                    NUM_ROLLOUTS + RESUME_ROLLOUTS,
                )
                collector_cutoff = boundary and not (
                    terminated or environment_truncated
                )
                truncated = environment_truncated or collector_cutoff
                counters["collector_cutoffs"] += int(collector_cutoff)
                with torch.no_grad():
                    next_value = float(
                        value(actor.normalize(torch.tensor(next_obs)[None])).item()
                    )
                for key, item in zip(
                    storage,
                    (
                        observation.copy(),
                        action[0].numpy(),
                        next_obs.copy(),
                        environment_reward,
                        terminated,
                        truncated,
                        old_log_prob,
                        old_value,
                        next_value,
                        environment_truncated,
                        collector_cutoff,
                    ),
                ):
                    storage[key].append(item)
                counters["environment_steps"] += 1
                observation = next_obs
                if (terminated or truncated) and not boundary:
                    env = ContinuousControl()
                    observation = env.reset(900000 + seed * 10000 + counters["resets"])
                    counters["resets"] += 1
            batch = {
                key: torch.tensor(np.asarray(items), dtype=torch.float32)
                for key, items in storage.items()
            }
            for _ in range(DISCRIMINATOR_STEPS):
                expert = dataset.sample(BATCH_SIZE, rng, split="train")
                indices = rng.integers(ROLLOUT_STEPS, size=BATCH_SIZE)
                expert_obs = torch.tensor(expert["observations"])
                expert_actions = torch.tensor(expert["actions"])
                expert_logits = discriminator(
                    actor.normalize(expert_obs), (expert_actions - bias) / scale
                )
                policy_logits = discriminator(
                    actor.normalize(batch["observations"][indices]),
                    (batch["actions"][indices] - bias) / scale,
                )
                d_loss = discriminator_loss(expert_logits, policy_logits)
                optimizers["discriminator"].zero_grad()
                d_loss.backward()
                optimizers["discriminator"].step()
                counters["discriminator_updates"] += 1
                seen.update(map(int, expert["episode_ids"]))
                discriminator_history.append(float(d_loss.detach()))
            with torch.no_grad():
                logits = discriminator(
                    actor.normalize(batch["observations"]),
                    (batch["actions"] - bias) / scale,
                )
                proxy_reward = gail_reward(logits)
                raw_advantage, returns = gae(
                    proxy_reward,
                    batch["old_value"][:, None],
                    batch["next_value"][:, None],
                    batch["terminated"][:, None],
                    batch["truncated"][:, None],
                    GAMMA,
                    TRACE_DECAY,
                )
                advantage = (raw_advantage - raw_advantage.mean()) / (
                    raw_advantage.std(unbiased=False) + 1e-8
                )
            old_log_prob = batch["old_log_prob"][:, None].detach().clone()
            for _ in range(PPO_EPOCHS):
                order = rng.permutation(ROLLOUT_STEPS)
                for start in range(0, ROLLOUT_STEPS, MINIBATCH_SIZE):
                    indices = order[start : start + MINIBATCH_SIZE]
                    log_prob = actor.log_prob(
                        batch["observations"][indices], batch["actions"][indices]
                    )
                    objective = ppo_clipped_objective(
                        log_prob, old_log_prob[indices], advantage[indices], CLIP_RATIO
                    )
                    sampled_log_prob = actor.sample(batch["observations"][indices])[1]
                    actor_loss = (
                        -objective.mean()
                        + ENTROPY_COEFFICIENT * sampled_log_prob.mean()
                    )
                    value_loss = (
                        0.5
                        * (
                            value(actor.normalize(batch["observations"][indices]))
                            - returns[indices]
                        )
                        .square()
                        .mean()
                    )
                    optimizers["actor"].zero_grad()
                    actor_loss.backward()
                    torch.nn.utils.clip_grad_norm_(actor.parameters(), 0.5)
                    optimizers["actor"].step()
                    optimizers["value"].zero_grad()
                    value_loss.backward()
                    torch.nn.utils.clip_grad_norm_(value.parameters(), 0.5)
                    optimizers["value"].step()
                    counters["updates"] += 1
                    counters["actor_updates"] += 1
                    counters["value_updates"] += 1
            proxy_history.append(float(proxy_reward.mean()))
            true_history.append(float(batch["environment_rewards"].mean()))
            rollouts.append(
                {
                    **{key: tensor.numpy() for key, tensor in batch.items()},
                    "discriminator_logits": logits.numpy(),
                    "proxy_rewards": proxy_reward.numpy(),
                    "advantages_raw": raw_advantage.numpy(),
                    "value_targets": returns.numpy(),
                }
            )
            if rollout + 1 == NUM_ROLLOUTS:
                save_checkpoint(
                    run_dir / "training.pth",
                    models=models,
                    optimizers=optimizers,
                    counters=counters,
                    boundary="update",
                    rngs={"data_and_shuffle": rng},
                    extra={"policy_config": config, "seed": seed},
                )
                actor, value, discriminator, models, optimizers = new_objects(config)
                state = load_checkpoint(
                    run_dir / "training.pth",
                    models=models,
                    optimizers=optimizers,
                    boundary="update",
                    rngs={"data_and_shuffle": rng},
                )
                counters = state["counters"]
                before_restore = counters["updates"]
                env = ContinuousControl()
                observation = env.reset(900000 + seed * 10000 + counters["resets"])
                counters["resets"] += 1
        save_checkpoint(
            run_dir / "final.pth",
            models=models,
            optimizers=optimizers,
            counters=counters,
            boundary="update",
            rngs={"data_and_shuffle": rng},
            extra={"policy_config": config, "seed": seed},
        )
        loaded, _ = load_policy(run_dir / "final.pth")
        final = evaluate_policy(
            ContinuousControl,
            deterministic_continuous(loaded, gaussian=True),
            np.arange(EVALUATION_EPISODES) + 740000 + seed * 100,
        )
        proxy_curves.append(proxy_history)
        true_curves.append(true_history)
        scores.append([float(final["returns"].mean())])
        np.savez_compressed(
            run_dir / "rollouts.npz",
            allow_pickle=False,
            **{key: np.stack([row[key] for row in rollouts]) for key in rollouts[0]},
            discriminator_losses=discriminator_history,
            **{f"initial_{k}": v for k, v in initial.items()},
            **{f"final_{k}": v for k, v in final.items()},
        )
        records.append(
            {
                "seed": seed,
                **counters,
                "resumed_updates": counters["updates"] - before_restore,
                "expert_training_episode_ids": sorted(seen),
                "initial_mean": float(initial["returns"].mean()),
                "loaded_final_mean": float(final["returns"].mean()),
                "evaluation_steps": int(
                    initial["lengths"].sum() + final["lengths"].sum()
                ),
                "seconds": time.perf_counter() - started,
            }
        )
        print(records[-1], flush=True)
    steps = np.arange(1, NUM_ROLLOUTS + RESUME_ROLLOUTS + 1) * ROLLOUT_STEPS
    save_report(
        output,
        {"Frozen discriminator proxy": np.asarray(proxy_curves)},
        steps=steps,
        xlabel="Additional real GAIL transitions",
        ylabel="Mean proxy reward per collected transition",
        title="GAIL proxy optimization is not true control evaluation",
        name="proxy",
    )
    save_report(
        output,
        {"True reward (logging only)": np.asarray(true_curves)},
        steps=steps,
        xlabel="Additional real GAIL transitions",
        ylabel="Mean true reward, never optimized directly",
        title="GAIL real-task diagnostics",
        name="training",
    )
    save_report(
        output,
        {"PPO-GAIL": np.asarray(scores)},
        steps=np.array([steps[-1]]),
        xlabel="Additional real training transitions",
        ylabel="Independent post-load true reward prefix",
        title="PPO-GAIL: fixed expert data and independent seeds",
        name="evaluation",
    )
    write_json(
        output / "protocol.json",
        {
            "status": "complete",
            "theory_ref": THEORY_REF,
            "historical_theory_ref": HISTORICAL_THEORY_REF,
            "torch": torch.__version__,
            "records": records,
            "expert_data": dataset.metadata,
            "reward_semantics": "expert=1/policy=0 logits; softplus(logit), frozen before GAE/PPO; no true environment reward in loss",
            "update_order": "Current rollout -> balanced discriminator steps -> fixed proxy/GAE/value targets -> PPO epochs",
            "seed_recipe": "torch=seed;expert batch/policy batch/shuffle=seed+6300;trainreset900000+seed*10000+reset_count;initial/final independent eval640000/740000+100*seed+episode",
            "checkpoint_actor": "models.actor, extra.policy_config; discriminator and value also saved for continued GAIL",
        },
    )
    print(output)
    return output


if __name__ == "__main__":
    main()
