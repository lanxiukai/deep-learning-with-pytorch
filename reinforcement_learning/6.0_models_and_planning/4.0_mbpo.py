"""MBPO: short probability-model branches mixed with real replay for full SAC.

Current A1 reference: ai-notebooks@a9023afa71ebca097dffabf786d770534a16848c,
A1-world-models/A1.0a-model-learning-and-planning.md sections 1 and 4.
MBPO remains a teaching extension illustrating short model data for SAC, not
one of the three current RL electives or an additional required A1 unit.

k=0 is the same no-model SAC base at identical real/gradient budgets. Models
fit real training trajectories only. Synthetic replay is cleared on every model
refit; each branch starts at a recorded real state and respects true endings.
The script saves/restores all models, optimizers, pools and RNGs, then actually
continues real collection/model/SAC updates before independent loaded evaluation.
"""

from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from dl_utils.deep_rl.checkpointing import load_checkpoint, save_checkpoint
from dl_utils.deep_rl.environments import ContinuousControl
from dl_utils.deep_rl.evaluation import deterministic_continuous, evaluate_policy
from dl_utils.deep_rl.networks import EntropyTemperature, SquashedGaussianActor, TwinQ
from dl_utils.deep_rl.replay import ReplayBuffer
from dl_utils.deep_rl.targets import frozen_parameters, make_target, soft_update
from dl_utils.model_based_rl.ensemble import ProbabilisticEnsemble
from dl_utils.model_based_rl.mbpo import ModelReplay
from dl_utils.model_based_rl.mbpo_records import (
    append_model_batch,
    append_transition,
    export_run,
    initial_records,
    pack_extra,
    restore_extra,
    save_comparison,
    source_files,
)
from dl_utils.training.experiment_reporting import create_run

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "output/reinforcement_learning/model_based/mbpo"
SEEDS = (17, 31)
BRANCH_LENGTHS = (0, 1, 3)
REAL_STEPS = 600
RESUME_STEPS = 30
HORIZON = 30
WARMUP = 90
REPLAY_CAPACITY = 5000
MODEL_REPLAY_CAPACITY = 5000
WIDTH = 64
BATCH_SIZE = 64
REAL_FRACTION = 0.5
MODEL_ROLLOUT_STARTS = 16
MODEL_MEMBERS = 3
MODEL_UPDATES = 20
MODEL_BATCH_SIZE = 64
MODEL_LR = 1e-3
REFIT_EVERY = 30
ACTOR_LR = 3e-4
CRITIC_LR = 1e-3
TEMPERATURE_LR = 3e-4
INITIAL_ALPHA = 0.2
GAMMA = 0.98
TAU = 0.01
RECORD_EVERY = 30
EVALUATION_EPISODES = 5


def new_objects(task):
    actor = SquashedGaussianActor(4, task.action_low, task.action_high, WIDTH)
    critic = TwinQ(4, 2, WIDTH)
    temperature = EntropyTemperature(INITIAL_ALPHA)
    dynamics = ProbabilisticEnsemble(4, 2, members=MODEL_MEMBERS, width=WIDTH)
    models = {
        "actor": actor,
        "critic": critic,
        "target_critic": make_target(critic),
        "temperature": temperature,
        "dynamics": dynamics,
    }
    optimizers = {
        "actor": torch.optim.Adam(actor.parameters(), lr=ACTOR_LR),
        "critic": torch.optim.Adam(critic.parameters(), lr=CRITIC_LR),
        "temperature": torch.optim.Adam(temperature.parameters(), lr=TEMPERATURE_LR),
        **{
            f"model{member}": torch.optim.Adam(network.parameters(), lr=MODEL_LR)
            for member, network in enumerate(dynamics.members)
        },
    }
    return (
        models,
        optimizers,
        ReplayBuffer(REPLAY_CAPACITY, 4, 2),
        ModelReplay(MODEL_REPLAY_CAPACITY, 4, 2),
    )


def main():
    if (
        not 0 < REAL_FRACTION < 1
        or int(BATCH_SIZE * REAL_FRACTION) < 1
        or WARMUP < max(BATCH_SIZE, 2 * HORIZON)
        or REAL_STEPS < WARMUP
        or REAL_STEPS + RESUME_STEPS > REPLAY_CAPACITY
    ):
        raise ValueError(
            "Require real/model batch portions, enough warmup and a real pool covering this recorded run."
        )
    torch.set_num_threads(1)
    task = ContinuousControl(HORIZON)
    target_entropy = -task.action_dim + float(
        np.log((task.action_high - task.action_low) / 2).sum()
    )
    config = {
        "seeds": SEEDS,
        "branch_lengths": BRANCH_LENGTHS,
        "real_steps": REAL_STEPS,
        "resumed_real_steps": RESUME_STEPS,
        "horizon": HORIZON,
        "warmup": WARMUP,
        "width": WIDTH,
        "batch_size": BATCH_SIZE,
        "real_fraction": REAL_FRACTION,
        "rollout_starts_per_real_step": MODEL_ROLLOUT_STARTS,
        "ensemble_members": MODEL_MEMBERS,
        "model_updates_per_member_per_refit": MODEL_UPDATES,
        "model_batch_size": MODEL_BATCH_SIZE,
        "model_lr": MODEL_LR,
        "refit_every_real_steps": REFIT_EVERY,
        "model_pool_lifetime": "clear all synthetic transitions on each model refit",
        "model_pool_capacity": MODEL_REPLAY_CAPACITY,
        "real_pool_capacity": REPLAY_CAPACITY,
        "actor_lr": ACTOR_LR,
        "critic_lr": CRITIC_LR,
        "temperature_lr": TEMPERATURE_LR,
        "initial_alpha": INITIAL_ALPHA,
        "gamma": GAMMA,
        "tau_per_sac_update": TAU,
        "target_entropy_env": target_entropy,
        "temperature_loss": "-exp(log_alpha)*(detached_logp_env+target_entropy_env)",
        "updates_per_real_step_after_warmup": 1,
        "evaluation_episodes": EVALUATION_EPISODES,
        "normalization": "dynamics only: real training trajectories; episode_id%5==0 held out",
        "reward_and_termination": "known task functions; learned state delta only",
        "torch_version": str(torch.__version__),
        "threads": 1,
        "seed_recipe": "Torch init=seed; PCG64 behavior/replay/model_replay/roots=seed+100/200/300/400; bootstrap=seed+1000+j; Torch behavior/model/learner=seed+2000/3000/4000",
    }
    output = create_run(
        OUTPUT_DIR,
        config,
        sources=source_files(Path(__file__), PROJECT_ROOT),
        project_root=PROJECT_ROOT,
    )
    score_curves, reward_curves, metrics = {}, {}, []
    for branch_length in BRANCH_LENGTHS:
        label = "No-model SAC" if branch_length == 0 else f"MBPO k={branch_length}"
        scores, reward_windows = [], []
        for seed in SEEDS:
            torch.manual_seed(seed)
            rngs = {
                name: np.random.default_rng(seed + offset)
                for name, offset in (
                    ("behavior", 100),
                    ("real_replay", 200),
                    ("model_replay", 300),
                    ("roots", 400),
                )
            }
            rngs.update(
                {
                    f"bootstrap{member}": np.random.default_rng(seed + 1000 + member)
                    for member in range(MODEL_MEMBERS)
                }
            )
            generators = {
                name: torch.Generator().manual_seed(seed + offset)
                for name, offset in (
                    ("behavior", 2000),
                    ("model", 3000),
                    ("learner", 4000),
                )
            }
            models, optimizers, real_pool, model_pool = new_objects(task)
            actor, critic = models["actor"], models["critic"]
            target_critic = models["target_critic"]
            temperature, dynamics = models["temperature"], models["dynamics"]
            initial = evaluate_policy(
                lambda: ContinuousControl(HORIZON),
                deterministic_continuous(actor, gaussian=True),
                np.arange(EVALUATION_EPISODES) + 50000 + seed * 100,
            )
            actor.train()
            counters, real_data, synthetic = initial_records()
            diagnostics, losses, bootstrap_indices = [], [], {}
            env = ContinuousControl(HORIZON)
            observation = env.reset(seed * 100000)
            run_dir = output / f"k{branch_length}_seed{seed}"
            run_dir.mkdir()
            started, updates_at_restore, model_updates_at_restore = perf_counter(), 0, 0
            for phase, boundary in enumerate((REAL_STEPS, REAL_STEPS + RESUME_STEPS)):
                while counters["real_steps"] < boundary:
                    if counters["real_steps"] < WARMUP:
                        action = (
                            rngs["behavior"]
                            .uniform(task.action_low, task.action_high)
                            .astype(np.float32)
                        )
                    else:
                        with torch.no_grad():
                            action = actor.sample(
                                torch.as_tensor(observation)[None],
                                generator=generators["behavior"],
                            )[0][0].numpy()
                    successor, reward, terminated, environment_truncated, _ = env.step(
                        action
                    )
                    cutoff = counters["real_steps"] + 1 == boundary and not (
                        terminated or environment_truncated
                    )
                    truncated = environment_truncated or cutoff
                    transition = (
                        observation,
                        action,
                        reward,
                        successor,
                        terminated,
                        truncated,
                    )
                    real_pool.add(*transition)
                    append_transition(
                        real_data,
                        (
                            *transition,
                            counters["episodes"],
                            environment_truncated,
                            cutoff,
                        ),
                    )
                    counters["real_steps"] += 1
                    counters["collector_cutoffs"] += int(cutoff)
                    if (
                        branch_length > 0
                        and counters["real_steps"] >= WARMUP
                        and (
                            counters["real_steps"] % REFIT_EVERY == 0
                            or counters["real_steps"] == boundary
                        )
                    ):
                        # Dynamics fit ONLY the real pool; synthetic replay never enters these tensors.
                        episode_ids = np.asarray(real_data["episode_ids"])
                        train_indices = np.flatnonzero(episode_ids % 5 != 0)
                        validation_indices = np.flatnonzero(episode_ids % 5 == 0)
                        obs = torch.as_tensor(real_pool.data["obs"][: len(real_pool)])
                        acts = torch.as_tensor(
                            real_pool.data["actions"][: len(real_pool)]
                        )
                        next_obs = torch.as_tensor(
                            real_pool.data["next_obs"][: len(real_pool)]
                        )
                        dynamics.requires_grad_(True).train()
                        dynamics.fit_normalization(
                            obs[train_indices],
                            acts[train_indices],
                            next_obs[train_indices],
                        )
                        for member, network in enumerate(dynamics.members):
                            rng = rngs[f"bootstrap{member}"]
                            bootstrap = rng.choice(
                                train_indices, len(train_indices), replace=True
                            )
                            bootstrap_indices[f"member{member}"] = bootstrap
                            for _ in range(MODEL_UPDATES):
                                indices = rng.choice(
                                    bootstrap, MODEL_BATCH_SIZE, replace=True
                                )
                                model_loss = dynamics.nll(
                                    member,
                                    obs[indices],
                                    acts[indices],
                                    next_obs[indices],
                                )
                                optimizer = optimizers[f"model{member}"]
                                optimizer.zero_grad(set_to_none=True)
                                model_loss.backward()
                                torch.nn.utils.clip_grad_norm_(
                                    network.parameters(), 10.0
                                )
                                optimizer.step()
                                counters["model_updates"] += 1
                        dynamics.requires_grad_(False).eval()
                        diagnostics.append(
                            {
                                "real_step": counters["real_steps"],
                                **dynamics.diagnostics(
                                    obs[validation_indices],
                                    acts[validation_indices],
                                    next_obs[validation_indices],
                                ),
                                "train_real_indices": train_indices,
                                "validation_real_indices": validation_indices,
                            }
                        )
                        counters["model_refits"] += 1
                        model_pool.clear(counters["real_steps"])
                        counters["model_pool_clears"] += 1
                    if counters["real_steps"] >= WARMUP:
                        if branch_length > 0:
                            # New short branches always start at actual recorded real states.
                            roots = real_pool.sample(
                                MODEL_ROLLOUT_STARTS, rngs["roots"]
                            )
                            branch_states = roots["obs"]
                            origin_indices = roots["indices"]
                            with torch.no_grad():
                                for depth in range(branch_length):
                                    if len(branch_states) == 0:
                                        break
                                    branch_actions, _ = actor.sample(
                                        branch_states, generator=generators["model"]
                                    )
                                    members = torch.randint(
                                        MODEL_MEMBERS,
                                        (len(branch_states),),
                                        generator=generators["model"],
                                    )
                                    branch_successors, work = dynamics.sample(
                                        branch_states,
                                        branch_actions,
                                        members,
                                        generator=generators["model"],
                                    )
                                    branch_rewards = np.asarray(
                                        task.reward_fn(
                                            branch_states.numpy(),
                                            branch_actions.numpy(),
                                            branch_successors.numpy(),
                                        )
                                    )
                                    branch_terminated = np.asarray(
                                        task.termination_fn(branch_successors.numpy()),
                                        dtype=bool,
                                    )
                                    branch_truncated = (
                                        depth + 1 == branch_length
                                    ) & ~branch_terminated
                                    append_model_batch(
                                        model_pool,
                                        synthetic,
                                        branch_states,
                                        branch_actions,
                                        branch_rewards,
                                        branch_successors,
                                        branch_terminated,
                                        branch_truncated,
                                        origin_indices,
                                        members,
                                        real_step=counters["real_steps"],
                                        depth=depth,
                                    )
                                    counters["synthetic_transitions"] += len(
                                        branch_states
                                    )
                                    for name, count in work.items():
                                        counters[name] += count
                                    alive = ~branch_terminated
                                    branch_states = branch_successors[alive]
                                    origin_indices = origin_indices[alive]
                        # Equal optimizer budgets. k=0 takes all B samples from real replay.
                        real_count = (
                            BATCH_SIZE
                            if branch_length == 0
                            else int(BATCH_SIZE * REAL_FRACTION)
                        )
                        real_batch = real_pool.sample(real_count, rngs["real_replay"])
                        fields = tuple(real_pool.data)
                        if branch_length > 0:
                            fake_batch = model_pool.sample(
                                BATCH_SIZE - real_count,
                                rngs["model_replay"],
                                real_step=counters["real_steps"],
                            )
                            if fake_batch["model_age"].max() >= REFIT_EVERY:
                                raise RuntimeError(
                                    "Synthetic replay exceeded its declared model-age lifetime."
                                )
                            counters["maximum_sampled_model_age"] = max(
                                counters["maximum_sampled_model_age"],
                                int(fake_batch["model_age"].max()),
                            )
                            batch = {
                                name: torch.cat(
                                    (real_batch[name], fake_batch[name]), dim=0
                                )
                                for name in fields
                            }
                        else:
                            batch = {name: real_batch[name] for name in fields}
                        counters["real_training_samples"] += real_count
                        counters["model_training_samples"] += BATCH_SIZE - real_count
                        # Complete SAC: twin target minimum, successor entropy and terminal mask.
                        with torch.no_grad():
                            next_action, next_log_probability = actor.sample(
                                batch["next_obs"], generator=generators["learner"]
                            )
                            target_first, target_second = target_critic(
                                batch["next_obs"], next_action
                            )
                            target_value = (
                                torch.minimum(target_first, target_second)
                                - temperature() * next_log_probability
                            )
                            target = (
                                batch["rewards"]
                                + GAMMA * (1 - batch["terminated"]) * target_value
                            )
                        first, second = critic(batch["obs"], batch["actions"])
                        critic_loss = (
                            0.5
                            * (
                                (first - target).square() + (second - target).square()
                            ).mean()
                        )
                        optimizers["critic"].zero_grad(set_to_none=True)
                        critic_loss.backward()
                        torch.nn.utils.clip_grad_norm_(critic.parameters(), 10.0)
                        optimizers["critic"].step()
                        with frozen_parameters(critic):
                            policy_action, log_probability = actor.sample(
                                batch["obs"], generator=generators["learner"]
                            )
                            first, second = critic(batch["obs"], policy_action)
                            actor_loss = (
                                temperature().detach() * log_probability
                                - torch.minimum(first, second)
                            ).mean()
                            optimizers["actor"].zero_grad(set_to_none=True)
                            actor_loss.backward()
                            optimizers["actor"].step()
                        alpha_loss = -(
                            temperature() * (log_probability.detach() + target_entropy)
                        ).mean()
                        optimizers["temperature"].zero_grad(set_to_none=True)
                        alpha_loss.backward()
                        optimizers["temperature"].step()
                        soft_update(target_critic, critic, TAU)
                        for name in (
                            "updates",
                            "actor_updates",
                            "temperature_updates",
                            "target_updates",
                        ):
                            counters[name] += 1
                        losses.append(
                            {
                                "real_step": counters["real_steps"],
                                "critic": float(critic_loss.detach()),
                                "actor": float(actor_loss.detach()),
                                "temperature_loss": float(alpha_loss.detach()),
                                "alpha": float(temperature().detach()),
                                "real_samples": real_count,
                                "model_samples": BATCH_SIZE - real_count,
                            }
                        )
                    observation = successor
                    if terminated or truncated:
                        counters["episodes"] += 1
                        if counters["real_steps"] < boundary:
                            env = ContinuousControl(HORIZON)
                            observation = env.reset(
                                seed * 100000 + counters["episodes"]
                            )
                checkpoint = run_dir / ("training.pth" if phase == 0 else "final.pth")
                save_checkpoint(
                    checkpoint,
                    models=models,
                    optimizers=optimizers,
                    counters=counters,
                    boundary="episode",
                    rngs=rngs,
                    replay=real_pool,
                    extra=pack_extra(
                        config,
                        branch_length,
                        model_pool,
                        real_data,
                        synthetic,
                        diagnostics,
                        losses,
                        bootstrap_indices,
                        generators,
                    ),
                )
                models, optimizers, real_pool, model_pool = new_objects(task)
                restored = load_checkpoint(
                    checkpoint,
                    models=models,
                    optimizers=optimizers,
                    boundary="episode",
                    rngs=rngs,
                    replay=real_pool,
                )
                actor, critic = models["actor"], models["critic"]
                target_critic = models["target_critic"]
                temperature, dynamics = models["temperature"], models["dynamics"]
                actor.train()
                dynamics.requires_grad_(False).eval()
                counters, records = restore_extra(restored, model_pool, generators)
                real_data, synthetic, diagnostics, losses, bootstrap_indices = records
                if phase == 0:
                    updates_at_restore, model_updates_at_restore = (
                        counters["updates"],
                        counters["model_updates"],
                    )
                    env = ContinuousControl(HORIZON)
                    observation = env.reset(seed * 100000 + counters["episodes"])
            if counters["updates"] <= updates_at_restore or (
                branch_length > 0
                and counters["model_updates"] <= model_updates_at_restore
            ):
                raise RuntimeError(
                    "Freshly loaded SAC/model objects must perform actual resumed updates."
                )
            training_seconds = perf_counter() - started
            final = evaluate_policy(
                lambda: ContinuousControl(HORIZON),
                deterministic_continuous(actor, gaussian=True),
                np.arange(EVALUATION_EPISODES) + 60000 + seed * 100,
            )
            expert = evaluate_policy(
                lambda: ContinuousControl(HORIZON),
                task.expert,
                np.arange(EVALUATION_EPISODES) + 60000 + seed * 100,
            )
            score, reward_window, metric = export_run(
                run_dir,
                seed=seed,
                branch_length=branch_length,
                counters=counters,
                records=(real_data, synthetic, diagnostics, losses, bootstrap_indices),
                evaluations=(initial, final, expert),
                restored_updates=(updates_at_restore, model_updates_at_restore),
                training_seconds=training_seconds,
                record_every=RECORD_EVERY,
            )
            scores.append([score])
            reward_windows.append(reward_window)
            metrics.append(metric)
        score_curves[label], reward_curves[label] = (
            np.asarray(scores),
            np.asarray(reward_windows),
        )
    save_comparison(
        output,
        metrics,
        score_curves,
        reward_curves,
        final_step=REAL_STEPS + RESUME_STEPS,
        record_every=RECORD_EVERY,
        real_fraction=REAL_FRACTION,
    )
    print(f"Saved MBPO: {output.relative_to(PROJECT_ROOT, walk_up=True)}")


if __name__ == "__main__":
    main()
