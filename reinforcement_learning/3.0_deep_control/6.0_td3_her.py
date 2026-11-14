"""Compare original-goal TD3 with the same TD3 learner plus future HER replay.

Retained extension: current 7.1 section6.3 is a map-only pointer, ai-notebooks
a9023afa71ebca097dffabf786d770534a16848c.
Historical pinned tutorial: 7.4e-goal-her.md sections1-4, ai-notebooks
16ff2bc193f898af62d9cc438a9a2a17cc1bb4bc; it is no longer a current tutorial.

Input: deterministic sparse goal reaching; success does not terminate and the
true finite horizon is in state. Output: full episode-boundary checkpoints,
raw replay, original-goal evaluations, update budgets, losses and plots.
Prerequisites: locked CPU PyTorch/NumPy/Matplotlib; no dataset or GPU.
"""

import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from dl_utils.deep_rl.checkpointing import load_checkpoint, save_checkpoint
from dl_utils.deep_rl.evaluation import (
    evaluate_goal_policy,
    save_goal_comparison,
    save_goal_run_records,
)
from dl_utils.deep_rl.goal_env import GoalReach, GoalTask
from dl_utils.deep_rl.goal_replay import GoalEpisodeReplay
from dl_utils.deep_rl.networks import DeterministicActor, TwinQ
from dl_utils.deep_rl.targets import (
    frozen_parameters,
    make_target,
    soft_update,
    td3_smoothed_action,
)
from dl_utils.filesystem.project_root import infer_project_root
from dl_utils.training.experiment_reporting import create_run

PROJECT_ROOT = infer_project_root()
OUTPUT_DIR = PROJECT_ROOT / "output/reinforcement_learning/td3_her"
TASK = GoalTask()
METHODS = {"td3_original": 0, "td3_her": 4}
SEEDS = (0, 1)
REAL_STEPS = 3000
PREFILL_STEPS = 300
AUTO_RESUME_REAL_STEPS = 1500
BATCH_SIZE = 64
HIDDEN_DIM = 64
REPLAY_CAPACITY_EPISODES = 256
ACTOR_LR = 3e-4
CRITIC_LR = 3e-4
GAMMA = 0.98
TAU = 0.005
POLICY_DELAY = 2
BEHAVIOR_NOISE = 0.2
TARGET_NOISE = 0.2
TARGET_NOISE_CLIP = 0.5
EVALUATE_EVERY = 750
EVALUATION_EPISODES = 30
RESUME_FROM = {}  # Optional (method,seed) -> complete episode checkpoint.
THEORY_REF = "a9023afa71ebca097dffabf786d770534a16848c"
HISTORICAL_THEORY_REF = "16ff2bc193f898af62d9cc438a9a2a17cc1bb4bc"


def new_objects():
    env = GoalReach(TASK)
    actor = DeterministicActor(4, env.action_low, env.action_high, HIDDEN_DIM)
    critic = TwinQ(4, 1, HIDDEN_DIM)
    models = {
        "actor": actor,
        "critic": critic,
        "actor_target": make_target(actor),
        "critic_target": make_target(critic),
    }
    optimizers = {
        "actor": torch.optim.Adam(actor.parameters(), lr=ACTOR_LR),
        "critic": torch.optim.Adam(critic.parameters(), lr=CRITIC_LR),
    }
    return models, optimizers, GoalEpisodeReplay(TASK, REPLAY_CAPACITY_EPISODES)


def episode_checkpoint_fields(models, optimizers, replay, rngs):
    """Package explicit learner objects for the existing checkpoint API."""
    return {
        "models": models,
        "optimizers": optimizers,
        "replay": replay,
        "rngs": rngs,
        "boundary": "episode",
    }


def evaluate(actor, *, seed, phase=0):
    """Use the fixed original-goal evaluation seed recipe from this entry."""
    seeds = [
        1_000_000_000 + seed * 100_000 + phase * 1000 + episode
        for episode in range(EVALUATION_EPISODES)
    ]
    return evaluate_goal_policy(actor, task=TASK, seeds=seeds)


def main():
    if (
        not SEEDS
        or len(set(SEEDS)) != len(SEEDS)
        or any(not isinstance(seed, int) or seed < 0 for seed in SEEDS)
    ):
        raise ValueError("SEEDS must contain distinct nonnegative integers.")
    if not METHODS or any(replay_k < 0 for replay_k in METHODS.values()):
        raise ValueError("Every comparison method needs a nonnegative replay_k.")
    if TASK.cutoff is not None or TASK.failure_bound is not None:
        raise ValueError(
            "The fixed-budget comparison uses true full horizons; optional physical/cutoff semantics are tested separately."
        )
    if any(
        isinstance(value, bool) or not isinstance(value, int) or value < 1
        for value in (
            REAL_STEPS,
            PREFILL_STEPS,
            AUTO_RESUME_REAL_STEPS,
            BATCH_SIZE,
            HIDDEN_DIM,
            POLICY_DELAY,
            EVALUATE_EVERY,
            EVALUATION_EPISODES,
        )
    ):
        raise ValueError("All update/evaluation budgets must be positive.")
    if (
        REAL_STEPS % TASK.horizon
        or AUTO_RESUME_REAL_STEPS % TASK.horizon
        or EVALUATE_EVERY % TASK.horizon
    ):
        raise ValueError(
            "Real, recovery and evaluation budgets must align with complete episodes."
        )
    if (
        not BATCH_SIZE <= PREFILL_STEPS < AUTO_RESUME_REAL_STEPS < REAL_STEPS
        or not 0 <= GAMMA <= 1
        or not 0 < TAU <= 1
    ):
        raise ValueError(
            "Require valid replay/prefill/recovery budgets, gamma and tau."
        )
    torch.set_num_threads(1)
    recipe = {
        "theory_ref": THEORY_REF,
        "theory": "7.1 section6.3 map-only; retained TD3/HER extension",
        "historical_theory_ref": HISTORICAL_THEORY_REF,
        "historical_theory": "7.4e-goal-her.md sections1-4 (removed current tutorial)",
        "task": asdict(TASK),
        "methods_replay_k": METHODS,
        "seeds": SEEDS,
        "real_steps": REAL_STEPS,
        "prefill_steps": PREFILL_STEPS,
        "automatic_resume_real_steps": AUTO_RESUME_REAL_STEPS,
        "batch_size": BATCH_SIZE,
        "hidden_dim": HIDDEN_DIM,
        "capacity_episodes": REPLAY_CAPACITY_EPISODES,
        "actor_lr": ACTOR_LR,
        "critic_lr": CRITIC_LR,
        "gamma": GAMMA,
        "tau": TAU,
        "policy_delay_critic_updates": POLICY_DELAY,
        "behavior_noise_half_range": BEHAVIOR_NOISE,
        "target_noise_half_range": TARGET_NOISE,
        "target_noise_clip_half_range": TARGET_NOISE_CLIP,
        "evaluate_every": EVALUATE_EVERY,
        "evaluation_episodes": EVALUATION_EPISODES,
        "torch_version": str(torch.__version__),
        "device": "cpu",
        "threads": 1,
        "seed_recipe": {
            "initial_parameters": "torch.manual_seed(seed), same across methods",
            "warmup": "seed+11",
            "behavior": "seed+22",
            "replay": "seed+33",
            "relabel": "seed+44",
            "target_noise": "seed+55",
            "train_env": "seed*1000000 + episode_index",
            "evaluation_env": "1000000000 + seed*100000 + phase*1000 + episode_index",
        },
        "interpretation": "HER changes labels, not real steps or gradient-update budgets; evaluation uses original task goals",
    }
    output = create_run(
        OUTPUT_DIR,
        recipe,
        sources=[
            Path(__file__).resolve().relative_to(PROJECT_ROOT),
            Path("dl_utils/deep_rl/__init__.py"),
            Path("dl_utils/deep_rl/goal_env.py"),
            Path("dl_utils/deep_rl/goal_replay.py"),
            Path("dl_utils/deep_rl/evaluation.py"),
            Path("dl_utils/deep_rl/environments.py"),
            Path("dl_utils/deep_rl/recurrent.py"),
            Path("dl_utils/deep_rl/networks.py"),
            Path("dl_utils/deep_rl/targets.py"),
            Path("dl_utils/deep_rl/checkpointing.py"),
            Path("dl_utils/training/checkpoints.py"),
            Path("dl_utils/runtime/randomness.py"),
            Path("dl_utils/training/experiment_reporting.py"),
            Path("dl_utils/plot/curves.py"),
        ],
        project_root=PROJECT_ROOT,
    )
    curves = {
        key: {method: [] for method in METHODS}
        for key in ("final_success", "ever_success", "returns")
    }
    summaries = {}
    experiment_started = time.perf_counter()
    for method, replay_k in METHODS.items():
        for seed in SEEDS:
            started = time.perf_counter()
            torch.manual_seed(seed)
            models, optimizers, replay = new_objects()
            rngs = {
                name: np.random.default_rng(seed + offset)
                for name, offset in (
                    ("warmup", 11),
                    ("behavior", 22),
                    ("replay", 33),
                    ("relabel", 44),
                    ("target_noise", 55),
                )
            }
            counters = {
                "real_steps": 0,
                "episodes": 0,
                "updates": 0,
                "actor_updates": 0,
                "target_updates": 0,
                "resumed_updates": 0,
                "automatic_resume_done": False,
                "evaluation_steps": 0,
                "original_goal_samples": 0,
                "her_samples": 0,
            }
            history, evaluations, training_episodes = [], [], []
            directory = output / f"{method}-seed-{seed}"
            directory.mkdir()
            if (method, seed) in RESUME_FROM:
                state = load_checkpoint(
                    RESUME_FROM[(method, seed)],
                    **episode_checkpoint_fields(models, optimizers, replay, rngs),
                )
                if (
                    state["extra"]["recipe"] != recipe
                    or state["extra"]["method"] != method
                    or state["extra"]["seed"] != seed
                ):
                    raise ValueError(
                        "Checkpoint task, method and fixed recipe must match."
                    )
                counters = state["counters"]
                history, evaluations, training_episodes = [
                    state["extra"][key]
                    for key in ("history", "evaluations", "training_episodes")
                ]
            checkpoint_extra = {
                "recipe": recipe,
                "method": method,
                "seed": seed,
                "history": history,
                "evaluations": evaluations,
                "training_episodes": training_episodes,
            }
            initial = evaluate(models["actor"], seed=seed)
            counters["evaluation_steps"] += initial["environment_steps"]
            if (
                not evaluations
                or evaluations[-1]["real_steps"] != counters["real_steps"]
            ):
                evaluations.append({"real_steps": counters["real_steps"], **initial})
            next_evaluation = (
                counters["real_steps"] // EVALUATE_EVERY + 1
            ) * EVALUATE_EVERY
            while counters["real_steps"] < REAL_STEPS:
                env = GoalReach(TASK)
                observation = env.reset(seed * 1_000_000 + counters["episodes"])
                original_goal = env.desired_goal.copy()
                states = [env.state.copy()]
                actions, rewards, failures, cutoffs = [], [], [], []
                ended, pending_updates, ever_success = False, 0, False
                while not ended:
                    if counters["real_steps"] < PREFILL_STEPS:
                        action = (
                            rngs["warmup"]
                            .uniform(env.action_low, env.action_high)
                            .astype(np.float32)
                        )
                    else:
                        with torch.no_grad():
                            action = models["actor"](
                                torch.as_tensor(observation)[None]
                            )[0].numpy()
                        action = np.clip(
                            action
                            + rngs["behavior"].normal(0, BEHAVIOR_NOISE, size=1)
                            * (env.action_high - env.action_low)
                            / 2,
                            env.action_low,
                            env.action_high,
                        ).astype(np.float32)
                    observation, reward, terminated, truncated, info = env.step(action)
                    states.append(env.state.copy())
                    actions.append(action.copy())
                    rewards.append(reward)
                    failures.append(info["physical_failure"])
                    cutoffs.append(truncated)
                    counters["real_steps"] += 1
                    pending_updates += int(counters["real_steps"] > PREFILL_STEPS)
                    ever_success = ever_success or info["success"]
                    ended = terminated or truncated
                replay.add_episode(
                    states, actions, original_goal, rewards, failures, cutoffs
                )
                counters["episodes"] += 1
                training_episodes.append(
                    {
                        "real_steps": counters["real_steps"],
                        "return": sum(rewards),
                        "ever_success": ever_success,
                        "length": len(actions),
                        "goal": original_goal.tolist(),
                    }
                )
                for _ in range(pending_updates):
                    batch = replay.sample(
                        BATCH_SIZE, rngs["replay"], rngs["relabel"], replay_k=replay_k
                    )
                    # The same replacement goal is present in both observations.
                    # Only real terminal flags suppress the TD3 bootstrap.
                    with torch.no_grad():
                        next_action = models["actor_target"](batch["next_obs"])
                        normalized_noise = torch.as_tensor(
                            rngs["target_noise"].normal(
                                0, TARGET_NOISE, size=batch["actions"].shape
                            ),
                            dtype=torch.float32,
                        )
                        next_action = td3_smoothed_action(
                            next_action,
                            normalized_noise,
                            models["actor_target"].action_scale,
                            torch.as_tensor(env.action_low),
                            torch.as_tensor(env.action_high),
                            TARGET_NOISE_CLIP,
                        )
                        target1, target2 = models["critic_target"](
                            batch["next_obs"], next_action
                        )
                        target = batch["rewards"] + GAMMA * (
                            1 - batch["terminated"]
                        ) * torch.minimum(target1, target2)
                    q1, q2 = models["critic"](batch["obs"], batch["actions"])
                    critic_loss = F.mse_loss(q1, target) + F.mse_loss(q2, target)
                    optimizers["critic"].zero_grad(set_to_none=True)
                    critic_loss.backward()
                    optimizers["critic"].step()
                    optimizers["critic"].zero_grad(set_to_none=True)
                    counters["updates"] += 1
                    if counters["automatic_resume_done"]:
                        counters["resumed_updates"] += 1
                    actor_loss_value = None
                    if counters["updates"] % POLICY_DELAY == 0:
                        # Freeze critic parameters while retaining dQ/da.
                        with frozen_parameters(models["critic"]):
                            actor_loss = (
                                -models["critic"]
                                .q1(batch["obs"], models["actor"](batch["obs"]))
                                .mean()
                            )
                            optimizers["actor"].zero_grad(set_to_none=True)
                            actor_loss.backward()
                            optimizers["actor"].step()
                        soft_update(models["actor_target"], models["actor"], TAU)
                        soft_update(models["critic_target"], models["critic"], TAU)
                        counters["actor_updates"] += 1
                        counters["target_updates"] += 1
                        actor_loss_value = actor_loss.detach().item()
                    her_count = int(batch["relabeled"].sum())
                    counters["her_samples"] += her_count
                    counters["original_goal_samples"] += BATCH_SIZE - her_count
                    history.append(
                        {
                            "real_steps": counters["real_steps"],
                            "update": counters["updates"],
                            "critic_loss": critic_loss.detach().item(),
                            "actor_loss": actor_loss_value,
                            "mean_q": q1.detach().mean().item(),
                            "her_samples": her_count,
                        }
                    )
                if (
                    counters["real_steps"] >= AUTO_RESUME_REAL_STEPS
                    and not counters["automatic_resume_done"]
                ):
                    counters["automatic_resume_done"] = True
                    save_checkpoint(
                        directory / "boundary_training.pth",
                        counters=counters,
                        **episode_checkpoint_fields(models, optimizers, replay, rngs),
                        extra=checkpoint_extra,
                    )
                    models, optimizers, replay = new_objects()
                    loaded = load_checkpoint(
                        directory / "boundary_training.pth",
                        **episode_checkpoint_fields(models, optimizers, replay, rngs),
                    )
                    counters = loaded["counters"]
                    checkpoint_extra = loaded["extra"]
                    history, evaluations, training_episodes = [
                        loaded["extra"][key]
                        for key in ("history", "evaluations", "training_episodes")
                    ]
                if counters["real_steps"] >= next_evaluation:
                    result = evaluate(models["actor"], seed=seed)
                    counters["evaluation_steps"] += result["environment_steps"]
                    evaluations.append({"real_steps": counters["real_steps"], **result})
                    print(
                        f"{method} seed={seed} real={counters['real_steps']} updates={counters['updates']} final_success={result['final_success_rate']:.3f} ever={result['ever_success_rate']:.3f}",
                        flush=True,
                    )
                    next_evaluation += EVALUATE_EVERY
            save_checkpoint(
                directory / "training.pth",
                counters=counters,
                **episode_checkpoint_fields(models, optimizers, replay, rngs),
                extra=checkpoint_extra,
            )
            reference = evaluate(models["actor"], seed=seed, phase=1)
            models, optimizers, replay = new_objects()
            loaded = load_checkpoint(
                directory / "training.pth",
                **episode_checkpoint_fields(models, optimizers, replay, rngs),
            )
            restored = evaluate(models["actor"], seed=seed, phase=1)
            if reference != restored:
                raise AssertionError(
                    "Loaded policy changed original-goal environment evaluation."
                )
            counters["evaluation_steps"] += (
                reference["environment_steps"] + restored["environment_steps"]
            )
            save_goal_run_records(
                directory,
                restored=restored,
                evaluations=evaluations,
                history=history,
                training_episodes=training_episodes,
            )
            for metric, key in (
                ("final_success", "final_success_rate"),
                ("ever_success", "ever_success_rate"),
                ("returns", "mean_return"),
            ):
                curves[metric][method].append([row[key] for row in evaluations])
            summaries[f"{method}-seed-{seed}"] = {
                "costs": {**counters, "wall_seconds": time.perf_counter() - started},
                "loaded_original_goal_evaluation": restored,
                "checkpoint_round_trip_equal": True,
                "checkpoint_updates": loaded["counters"]["updates"],
            }
    steps = np.arange(0, REAL_STEPS + 1, EVALUATE_EVERY)
    save_goal_comparison(
        output,
        curves,
        steps=steps,
        seeds=SEEDS,
        goal_bounds=(TASK.goal_low, TASK.goal_high),
        summaries=summaries,
        experiment_started=experiment_started,
    )
    print(output)
    return output


if __name__ == "__main__":
    main()
