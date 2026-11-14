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

from dl_utils.deep_rl.checkpointing import load_checkpoint, save_checkpoint
from dl_utils.deep_rl.environments import ContinuousControl
from dl_utils.deep_rl.evaluation import deterministic_continuous, evaluate_policy
from dl_utils.deep_rl.networks import EntropyTemperature, TwinQ, ValueNetwork
from dl_utils.deep_rl.targets import (
    frozen_parameters,
    make_target,
    sac_bootstrap,
    soft_update,
)
from dl_utils.filesystem.project_root import infer_project_root
from dl_utils.policy_learning.datasets import load_dataset
from dl_utils.policy_learning.normalized_policies import (
    NormalizedGaussianPolicy,
    dataset_policy_config,
    load_policy,
)
from dl_utils.policy_learning.offline_losses import (
    advantage_weights,
    cql_penalty,
    expectile_loss,
)
from dl_utils.training.experiment_reporting import create_run, save_report, write_json

PROJECT_ROOT = infer_project_root()
DATA_DIR = PROJECT_ROOT / "data/reinforcement_learning/mixed_control_v1"
OUTPUT_DIR = PROJECT_ROOT / "output/reinforcement_learning/offline_rl/comparison"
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
    if min(NUM_UPDATES, RESUME_UPDATES, BATCH_SIZE, CANDIDATES_PER_SOURCE) < 1:
        raise ValueError("Require positive offline/resume/candidate budgets.")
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
            Path("dl_utils/policy_learning/offline_losses.py"),
            Path("dl_utils/training/experiment_reporting.py"),
        ],
        project_root=PROJECT_ROOT,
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
            for _ in range(NUM_UPDATES + RESUME_UPDATES):
                raw = dataset.sample(BATCH_SIZE, rng, split="train")
                obs = torch.tensor(raw["observations"], dtype=torch.float32)
                actions = torch.tensor(raw["actions"], dtype=torch.float32)
                next_obs = torch.tensor(raw["next_observations"], dtype=torch.float32)
                rewards = torch.tensor(raw["rewards"], dtype=torch.float32)[:, None]
                mask = 1 - torch.tensor(raw["terminated"], dtype=torch.float32)[:, None]
                normalized, next_normalized = (
                    actor.normalize(obs),
                    actor.normalize(next_obs),
                )
                value_loss_value, critic_loss_value, gap_value, alpha_value = (
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                )
                if method == "bc":
                    actor_loss = -actor.log_prob(obs, actions).mean()
                    optimizers["actor"].zero_grad()
                    actor_loss.backward()
                    torch.nn.utils.clip_grad_norm_(actor.parameters(), 5.0)
                    optimizers["actor"].step()
                elif method == "iql":
                    # V -> actor with updated V/old target Q -> Q -> target EMA.
                    with torch.no_grad():
                        old_q1, old_q2 = models["target_critic"](normalized, actions)
                        old_min_q = torch.minimum(old_q1, old_q2)
                    value_prediction = models["value"](normalized)
                    value_loss = expectile_loss(
                        old_min_q - value_prediction, EXPECTILE
                    ).mean()
                    optimizers["value"].zero_grad()
                    value_loss.backward()
                    optimizers["value"].step()
                    counters["value_updates"] += 1
                    with torch.no_grad():
                        updated_value = models["value"](normalized)
                        weights = advantage_weights(
                            old_min_q - updated_value,
                            ADVANTAGE_INVERSE_TEMPERATURE,
                            MAXIMUM_WEIGHT,
                        )
                    actor_loss = -(weights * actor.log_prob(obs, actions)).mean()
                    optimizers["actor"].zero_grad()
                    actor_loss.backward()
                    torch.nn.utils.clip_grad_norm_(actor.parameters(), 5.0)
                    optimizers["actor"].step()
                    with torch.no_grad():
                        next_value = models["value"](next_normalized)
                        target = rewards + GAMMA * mask * next_value
                    if counters["updates"] == 0:
                        np.savez_compressed(
                            run_dir / "iql_update_audit.npz",
                            allow_pickle=False,
                            old_target_min_q=old_min_q.numpy(),
                            value_before=value_prediction.detach().numpy(),
                            updated_value=updated_value.numpy(),
                            actor_weights=weights.numpy(),
                            rewards=rewards.numpy(),
                            bootstrap_mask=mask.numpy(),
                            next_value=next_value.numpy(),
                            q_target=target.numpy(),
                        )
                    q1, q2 = models["critic"](normalized, actions)
                    critic_loss = (
                        0.5 * ((q1 - target).square() + (q2 - target).square()).mean()
                    )
                    optimizers["critic"].zero_grad()
                    critic_loss.backward()
                    optimizers["critic"].step()
                    counters["critic_updates"] += 1
                    soft_update(models["target_critic"], models["critic"], TAU)
                    counters["target_updates"] += 1
                    value_loss_value, critic_loss_value = (
                        float(value_loss.detach()),
                        float(critic_loss.detach()),
                    )
                else:
                    with torch.no_grad():
                        next_action, next_log_prob = actor.sample(next_obs)
                        target_q1, target_q2 = models["target_critic"](
                            next_normalized, next_action
                        )
                        target = rewards + GAMMA * mask * sac_bootstrap(
                            target_q1, target_q2, next_log_prob, models["temperature"]()
                        )
                    q1, q2 = models["critic"](normalized, actions)
                    bellman_loss = (
                        0.5 * ((q1 - target).square() + (q2 - target).square()).mean()
                    )
                    if method == "cql":
                        with torch.no_grad():
                            count = CANDIDATES_PER_SOURCE
                            repeated_obs = (
                                obs[:, None, :].expand(-1, count, -1).reshape(-1, 4)
                            )
                            repeated_next = (
                                next_obs[:, None, :]
                                .expand(-1, count, -1)
                                .reshape(-1, 4)
                            )
                            current_actions, current_logp = actor.sample(repeated_obs)
                            next_actions, next_logp = actor.sample(repeated_next)
                            uniform_actions = low + (high - low) * torch.rand(
                                BATCH_SIZE, count, 2
                            )
                            candidates = torch.cat(
                                (
                                    uniform_actions,
                                    current_actions.reshape(BATCH_SIZE, count, 2),
                                    next_actions.reshape(BATCH_SIZE, count, 2),
                                ),
                                dim=1,
                            )
                            densities = torch.cat(
                                (
                                    uniform_log_density.expand(BATCH_SIZE, count, 1),
                                    current_logp.reshape(BATCH_SIZE, count, 1),
                                    next_logp.reshape(BATCH_SIZE, count, 1),
                                ),
                                dim=1,
                            )
                        # Every proposal, including next-policy actions, is evaluated at s.
                        current_states = (
                            normalized[:, None, :]
                            .expand(-1, 3 * count, -1)
                            .reshape(-1, 4)
                        )
                        candidate_q1, candidate_q2 = models["critic"](
                            current_states, candidates.reshape(-1, 2)
                        )
                        penalty1 = cql_penalty(
                            q1,
                            candidate_q1.reshape(BATCH_SIZE, 3 * count, 1),
                            densities,
                            temperature=CQL_TEMPERATURE,
                        )
                        penalty2 = cql_penalty(
                            q2,
                            candidate_q2.reshape(BATCH_SIZE, 3 * count, 1),
                            densities,
                            temperature=CQL_TEMPERATURE,
                        )
                        if counters["updates"] == 0:
                            np.savez_compressed(
                                run_dir / "cql_proposal_audit.npz",
                                allow_pickle=False,
                                observations=obs.numpy(),
                                next_observations=next_obs.numpy(),
                                normalized_observations=normalized.numpy(),
                                candidate_critic_observations=current_states.reshape(
                                    BATCH_SIZE, 3 * count, 4
                                ).numpy(),
                                candidate_actions=candidates.numpy(),
                                proposal_log_prob=densities.numpy(),
                                data_q1=q1.detach().numpy(),
                                candidate_q1=candidate_q1.detach()
                                .reshape(BATCH_SIZE, 3 * count, 1)
                                .numpy(),
                                penalty1=penalty1.detach().numpy(),
                            )
                        gap = (penalty1 + penalty2).mean()
                        critic_loss = bellman_loss + CQL_COEFFICIENT * gap
                        gap_value = float(gap.detach())
                        counters["candidate_q_evaluations"] += (
                            2 * BATCH_SIZE * 3 * count
                        )
                    else:
                        critic_loss = (
                            bellman_loss  # beta_CQL=0 direct offline-SAC baseline.
                        )
                    optimizers["critic"].zero_grad()
                    critic_loss.backward()
                    torch.nn.utils.clip_grad_norm_(models["critic"].parameters(), 10.0)
                    optimizers["critic"].step()
                    counters["critic_updates"] += 1
                    with frozen_parameters(models["critic"]):
                        policy_action, log_prob = actor.sample(obs)
                        policy_q1, policy_q2 = models["critic"](
                            normalized, policy_action
                        )
                        actor_loss = (
                            models["temperature"]().detach() * log_prob
                            - torch.minimum(policy_q1, policy_q2)
                        ).mean()
                        optimizers["actor"].zero_grad()
                        actor_loss.backward()
                        optimizers["actor"].step()
                    temperature_loss = -(
                        models["temperature"]() * (log_prob.detach() + target_entropy)
                    ).mean()
                    optimizers["temperature"].zero_grad()
                    temperature_loss.backward()
                    optimizers["temperature"].step()
                    counters["temperature_updates"] += 1
                    soft_update(models["target_critic"], models["critic"], TAU)
                    counters["target_updates"] += 1
                    critic_loss_value, alpha_value = (
                        float(critic_loss.detach()),
                        float(models["temperature"]().detach()),
                    )
                counters["updates"] += 1
                counters["actor_updates"] += 1
                seen.update(map(int, raw["episode_ids"]))
                history.append(float(actor_loss.detach()))
                diagnostics.append(
                    [value_loss_value, critic_loss_value, gap_value, alpha_value]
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
            loaded, _ = load_policy(run_dir / "final.pth")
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
