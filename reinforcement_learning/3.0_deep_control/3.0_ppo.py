"""Compare clipped and ordinary probability-ratio updates with frozen GAE.

Real balance rollouts retain endpoint observations and both end masks. Save/load
at learner-update boundaries, resume after an explicit new reset, then evaluate
in independent environments. CPU; no pretrained models or external dataset.
Each method starts from matched networks and collects its own fresh on-policy
rollouts. The only update difference is clipping the probability-ratio surrogate.
Evaluation now passes the training gamma explicitly for discounted-return logs.
Current reading: 7.3c, ai-notebooks@9313f2c11cea1a9d69bf025ceb193a1bf84e2b8d.
"""

import time
from itertools import product
from pathlib import Path

import numpy as np
import torch

from dl_utils.deep_rl.checkpointing import load_checkpoint, save_checkpoint
from dl_utils.deep_rl.environments import DiscreteBalance
from dl_utils.deep_rl.evaluation import evaluate_policy, greedy_discrete
from dl_utils.deep_rl.networks import CategoricalActor, ValueNetwork
from dl_utils.deep_rl.targets import (
    gae,
    ppo_clipped_objective,
    ppo_unclipped_objective,
)
from dl_utils.filesystem.project_root import infer_project_root
from dl_utils.training.experiment_reporting import create_run, save_report, write_json

PROJECT_ROOT = infer_project_root()
OUTPUT_DIR = PROJECT_ROOT / "output/reinforcement_learning/deep_rl/ppo"
SEEDS = (7, 19)
NUM_ROLLOUTS = 40
RESUME_ROLLOUTS = 2
ROLLOUT_STEPS = 256
EPOCHS = 4
MINIBATCH_SIZE = 64
HORIZON = 80
HIDDEN_DIM = 64
GAMMA = 0.98
TRACE_DECAY = 0.95
CLIP_RATIO = 0.2
ACTOR_LR = 3e-4
VALUE_LR = 1e-3
ENTROPY_COEFFICIENT = 0.005
EVALUATION_EPISODES = 10
THEORY_REF = "9313f2c11cea1a9d69bf025ceb193a1bf84e2b8d"
VARIANTS = {"ppo_clip": "PPO", "unclipped_ratio": "Unclipped ratio"}
OPTIMIZATION_METRICS = {
    "actor_loss_with_entropy": "Negative mean surrogate minus entropy coefficient times mean categorical entropy",
    "value_half_mse": "Half mean squared error against frozen raw-GAE-plus-old-value labels",
    "sampled_log_ratio_mean": "Mean old_log_prob minus current_log_prob on sampled old actions; may be negative and is not exact categorical KL",
    "ratio_outside_clip_fraction": "Fraction with abs(ratio-1)>clip_ratio in either method; not the fraction of zero-gradient samples",
    "categorical_entropy": "Mean categorical entropy over current minibatch states",
    "active_surrogate_clip_fraction": "Fraction limited by the signed surrogate clip: positive advantage above upper bound or negative advantage below lower bound; zero for the unclipped method",
}


def new_objects():
    actor, value = CategoricalActor(3, 3, HIDDEN_DIM), ValueNetwork(3, HIDDEN_DIM)
    models = {"actor": actor, "value": value}
    optimizers = {
        "actor": torch.optim.Adam(actor.parameters(), lr=ACTOR_LR),
        "value": torch.optim.Adam(value.parameters(), lr=VALUE_LR),
    }
    return actor, value, models, optimizers


def main():
    if min(NUM_ROLLOUTS, RESUME_ROLLOUTS, ROLLOUT_STEPS, EPOCHS, MINIBATCH_SIZE) < 1:
        raise ValueError("All collection and learner budgets must be positive.")
    torch.set_num_threads(1)
    output = create_run(
        OUTPUT_DIR,
        {
            "theory_ref": THEORY_REF,
            "theory": "7.3c GAE/PPO mainline",
            "coverage": "Matched PPO-Clip versus ordinary unclipped probability-ratio surrogate",
            "variants": VARIANTS,
            "comparison": "Only the ratio surrogate is clipped or left unclipped; matched initialization and fixed hyperparameters, independent fresh on-policy collection after every rollout update",
            "seeds": SEEDS,
            "rollouts": NUM_ROLLOUTS,
            "resume_rollouts": RESUME_ROLLOUTS,
            "rollout_steps": ROLLOUT_STEPS,
            "epochs": EPOCHS,
            "minibatch_size": MINIBATCH_SIZE,
            "horizon": HORIZON,
            "hidden_dim": HIDDEN_DIM,
            "gamma": GAMMA,
            "lambda": TRACE_DECAY,
            "clip_ratio": CLIP_RATIO,
            "actor_lr": ACTOR_LR,
            "value_lr": VALUE_LR,
            "entropy_coefficient": ENTROPY_COEFFICIENT,
            "evaluation_episodes": EVALUATION_EPISODES,
            "evaluation_gamma": GAMMA,
            "evaluation_action_rule": "Greedy action from the frozen post-load categorical actor",
            "evaluation_returns": "returns: undiscounted episode sum; discounted_returns: sum of gamma^t times reward from episode start",
            "selection": "Evaluate the final fixed-budget checkpoint; no checkpoint or hyperparameter selection",
            "transitions_per_variant_seed": (NUM_ROLLOUTS + RESUME_ROLLOUTS)
            * ROLLOUT_STEPS,
            "optimizer_steps_per_variant_seed": (NUM_ROLLOUTS + RESUME_ROLLOUTS)
            * EPOCHS
            * ((ROLLOUT_STEPS + MINIBATCH_SIZE - 1) // MINIBATCH_SIZE),
            "optimizer_step_unit": "One actor optimizer step and one value optimizer step per minibatch",
            "surrogate_weighting": "Uniform collected transitions with discounted GAE, not an exact gamma^t initial-state estimator",
            "critic_labels": "Raw frozen GAE + old value before actor-only advantage normalization",
            "advantage_normalization": "Mean and population standard deviation over one complete rollout, fixed for all minibatch epochs",
            "optimization_metrics": OPTIMIZATION_METRICS,
            "optimization_metric_timing": "Each row is evaluated before that minibatch's actor/value optimizer steps, in rollout/epoch/minibatch order",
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
            Path("dl_utils/training/experiment_reporting.py"),
        ],
        project_root=PROJECT_ROOT,
    )
    curves = {label: [] for label in VARIANTS.values()}
    scores = {label: [] for label in VARIANTS.values()}
    discounted_scores = {label: [] for label in VARIANTS.values()}
    records = []
    for variant, seed in product(VARIANTS, SEEDS):
        # Restart both network and sampling RNGs; methods never share later data.
        started = time.perf_counter()
        torch.manual_seed(seed)
        shuffle_rng = np.random.default_rng(seed + 3000)
        rngs = {"minibatches": shuffle_rng}
        actor, value, models, optimizers = new_objects()
        factory = lambda: DiscreteBalance(HORIZON)
        initial = evaluate_policy(
            factory,
            greedy_discrete(actor),
            np.arange(EVALUATION_EPISODES) + 700000 + seed * 100,
            gamma=GAMMA,
        )
        actor.train()
        env = factory()
        observation = env.reset(seed * 100000)
        counters = {
            "rollouts": 0,
            "environment_steps": 0,
            "updates": 0,
            "resets": 1,
            "collector_cutoffs": 0,
        }
        run_dir = output / (
            f"seed{seed}" if variant == "ppo_clip" else f"unclipped_seed{seed}"
        )
        run_dir.mkdir()
        batches, metrics, reward_curve = [], [], []
        updates_at_restore = 0
        for rollout in range(NUM_ROLLOUTS + RESUME_ROLLOUTS):
            storage = {
                key: []
                for key in (
                    "obs",
                    "actions",
                    "next_obs",
                    "rewards",
                    "terminated",
                    "truncated",
                    "old_log_prob",
                    "old_value",
                    "next_value",
                    "environment_truncated",
                    "collector_cutoff",
                )
            }
            for collection_step in range(ROLLOUT_STEPS):
                with torch.no_grad():
                    tensor_obs = torch.as_tensor(observation)[None]
                    distribution = actor.distribution(tensor_obs)
                    sampled = distribution.sample()
                    action = int(sampled.item())
                    log_prob = float(distribution.log_prob(sampled).item())
                    old_value = float(value(tensor_obs).item())
                next_obs, reward, terminated, truncated, _ = env.step(action)
                environment_truncated = truncated
                reset_boundary = (
                    collection_step == ROLLOUT_STEPS - 1
                    and rollout + 1 in (NUM_ROLLOUTS, NUM_ROLLOUTS + RESUME_ROLLOUTS)
                )
                collector_cutoff = reset_boundary and not (
                    terminated or environment_truncated
                )
                truncated = environment_truncated or collector_cutoff
                counters["collector_cutoffs"] += int(collector_cutoff)
                with torch.no_grad():
                    next_value = float(value(torch.as_tensor(next_obs)[None]).item())
                for key, item in zip(
                    storage,
                    (
                        observation.copy(),
                        action,
                        next_obs.copy(),
                        reward,
                        terminated,
                        truncated,
                        log_prob,
                        old_value,
                        next_value,
                        environment_truncated,
                        collector_cutoff,
                    ),
                ):
                    storage[key].append(item)
                counters["environment_steps"] += 1
                observation = next_obs
                if (terminated or truncated) and not reset_boundary:
                    env = factory()
                    observation = env.reset(seed * 100000 + counters["resets"])
                    counters["resets"] += 1
            batch = {
                key: torch.as_tensor(
                    np.asarray(items),
                    dtype=torch.int64 if key == "actions" else torch.float32,
                )
                for key, items in storage.items()
            }
            raw_advantage, returns = gae(
                batch["rewards"][:, None],
                batch["old_value"][:, None],
                batch["next_value"][:, None],
                batch["terminated"][:, None],
                batch["truncated"][:, None],
                GAMMA,
                TRACE_DECAY,
            )
            advantage = (
                (
                    (raw_advantage - raw_advantage.mean())
                    / (raw_advantage.std(unbiased=False) + 1e-8)
                )
                .detach()
                .clone()
            )
            old_log_prob = batch["old_log_prob"][:, None].detach().clone()
            returns = returns.detach().clone()
            for _ in range(EPOCHS):
                order = shuffle_rng.permutation(ROLLOUT_STEPS)
                for start in range(0, ROLLOUT_STEPS, MINIBATCH_SIZE):
                    indices = order[start : start + MINIBATCH_SIZE]
                    distribution = actor.distribution(batch["obs"][indices])
                    log_prob = distribution.log_prob(batch["actions"][indices])[:, None]
                    if variant == "ppo_clip":
                        surrogate = ppo_clipped_objective(
                            log_prob,
                            old_log_prob[indices],
                            advantage[indices],
                            CLIP_RATIO,
                        )
                    else:
                        surrogate = ppo_unclipped_objective(
                            log_prob, old_log_prob[indices], advantage[indices]
                        )
                    entropy = distribution.entropy().mean()
                    actor_loss = -surrogate.mean() - ENTROPY_COEFFICIENT * entropy
                    value_loss = (
                        0.5
                        * (value(batch["obs"][indices]) - returns[indices])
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
                    with torch.no_grad():
                        ratio = (log_prob - old_log_prob[indices]).exp()
                        active_clip = (
                            ((advantage[indices] > 0) & (ratio > 1 + CLIP_RATIO))
                            | ((advantage[indices] < 0) & (ratio < 1 - CLIP_RATIO))
                        ) & (variant == "ppo_clip")
                        metrics.append(
                            [
                                float(actor_loss.detach()),
                                float(value_loss.detach()),
                                float((old_log_prob[indices] - log_prob).mean()),
                                float(((ratio - 1).abs() > CLIP_RATIO).float().mean()),
                                float(entropy),
                                float(active_clip.float().mean()),
                            ]
                        )
            reward_curve.append(float(batch["rewards"].mean()))
            batches.append(
                {
                    **{k: v.numpy() for k, v in batch.items()},
                    "raw_advantage": raw_advantage.numpy(),
                    "actor_advantage": advantage.numpy(),
                    "returns": returns.numpy(),
                    "old_log_prob_snapshot": old_log_prob.numpy(),
                }
            )
            counters["rollouts"] += 1
            if counters["rollouts"] == NUM_ROLLOUTS:
                save_checkpoint(
                    run_dir / "training.pth",
                    models=models,
                    optimizers=optimizers,
                    counters=counters,
                    boundary="update",
                    rngs=rngs,
                )
                actor, value, models, optimizers = new_objects()
                restored = load_checkpoint(
                    run_dir / "training.pth",
                    models=models,
                    optimizers=optimizers,
                    boundary="update",
                    rngs=rngs,
                )
                counters = restored["counters"]
                updates_at_restore = counters["updates"]
                env = factory()
                observation = env.reset(seed * 100000 + counters["resets"])
                counters["resets"] += 1
            print(
                f"{variant} seed{seed}: rollout {rollout + 1}, mean reward {reward_curve[-1]:.3f}",
                flush=True,
            ) if rollout % 10 == 0 else None
        save_checkpoint(
            run_dir / "final.pth",
            models=models,
            optimizers=optimizers,
            counters=counters,
            boundary="update",
            rngs=rngs,
        )
        actor, value, models, optimizers = new_objects()
        load_checkpoint(
            run_dir / "final.pth",
            models=models,
            optimizers=optimizers,
            boundary="update",
            rngs=rngs,
        )
        final = evaluate_policy(
            factory,
            greedy_discrete(actor),
            np.arange(EVALUATION_EPISODES) + 800000 + seed * 100,
            gamma=GAMMA,
        )
        curves[VARIANTS[variant]].append(reward_curve)
        scores[VARIANTS[variant]].append([float(final["returns"].mean())])
        discounted_scores[VARIANTS[variant]].append(
            [float(final["discounted_returns"].mean())]
        )
        np.savez_compressed(
            run_dir / "rollouts.npz",
            allow_pickle=False,
            **{key: np.stack([batch[key] for batch in batches]) for key in batches[0]},
            optimization_metrics=np.asarray(metrics),
            optimization_metric_names=np.asarray(list(OPTIMIZATION_METRICS)),
            **{f"initial_{k}": v for k, v in initial.items()},
            **{f"final_{k}": v for k, v in final.items()},
        )
        records.append(
            {
                "seed": seed,
                "variant": variant,
                "artifact_directory": run_dir.relative_to(output).as_posix(),
                **counters,
                "actor_updates": counters["updates"],
                "value_updates": counters["updates"],
                "resumed_updates": counters["updates"] - updates_at_restore,
                # Retain existing mean fields as aliases for undiscounted return.
                "initial_mean": float(initial["returns"].mean()),
                "loaded_final_mean": float(final["returns"].mean()),
                "initial_undiscounted_mean": float(initial["returns"].mean()),
                "loaded_final_undiscounted_mean": float(final["returns"].mean()),
                "initial_discounted_mean": float(initial["discounted_returns"].mean()),
                "loaded_final_discounted_mean": float(
                    final["discounted_returns"].mean()
                ),
                "evaluation_steps": int(
                    initial["lengths"].sum() + final["lengths"].sum()
                ),
                "seconds": time.perf_counter() - started,
            }
        )
    save_report(
        output,
        {label: np.asarray(values) for label, values in curves.items()},
        steps=np.arange(1, NUM_ROLLOUTS + RESUME_ROLLOUTS + 1) * ROLLOUT_STEPS,
        xlabel="Real training transitions",
        ylabel="Mean collected reward per transition",
        title="Clipped versus unclipped ratio updates with frozen GAE",
        name="training",
    )
    save_report(
        output,
        {label: np.asarray(values) for label, values in scores.items()},
        steps=np.array([(NUM_ROLLOUTS + RESUME_ROLLOUTS) * ROLLOUT_STEPS]),
        xlabel="Real training transitions",
        ylabel="Independent post-load greedy undiscounted return",
        title="Fixed-budget ratio-surrogate comparison: undiscounted return",
        name="evaluation",
    )
    save_report(
        output,
        {label: np.asarray(values) for label, values in discounted_scores.items()},
        steps=np.array([(NUM_ROLLOUTS + RESUME_ROLLOUTS) * ROLLOUT_STEPS]),
        xlabel="Real training transitions",
        ylabel=f"Independent post-load greedy discounted return (gamma={GAMMA})",
        title="Fixed-budget ratio-surrogate comparison: discounted return",
        metadata={"gamma": GAMMA},
        name="discounted_evaluation",
    )
    write_json(
        output / "protocol.json",
        {
            "status": "complete",
            "theory_ref": THEORY_REF,
            "torch": torch.__version__,
            "records": records,
            "variants": VARIANTS,
            "comparison": "Identical initialization and budgets; each method collects fresh data from its own latest policy, not a shared reused dataset",
            "evaluation_gamma": GAMMA,
            "evaluation_action_rule": "Independent seeded environments, frozen loaded actor, greedy categorical action",
            "return_metrics": "initial_mean/loaded_final_mean are legacy aliases of initial_undiscounted_mean/loaded_final_undiscounted_mean; discounted means use the explicit training gamma",
            "metric_correction": "Earlier PPO runs omitted evaluation gamma and therefore stored gamma=1 discounted_returns equal to undiscounted returns. Earlier artifacts remain unchanged; their undiscounted returns remain valid.",
            "selection": "Final fixed-budget checkpoint only; no tuning for superiority",
            "optimization_metrics": OPTIMIZATION_METRICS,
            "optimization_metric_timing": "Before each minibatch optimizer step; saved columns follow optimization_metric_names",
            "uncertainty": "Each seed is an independent training run within a method; evaluation episodes estimate each fixed policy, and plot quantiles are descriptive across runs rather than confidence intervals",
            "seed_recipe": "torch=seed; shuffle=seed+3000; reset=seed*100000+reset_count; independent evaluation=700000/800000+100*seed+episode",
            "resumption": "Update-boundary models/optimizers/RNG restored; unfinished physical episode discarded with an explicit new reset",
            "snapshots": "Old logp/value, raw GAE and critic return fixed for all epochs",
        },
    )
    print(output)
    return output


if __name__ == "__main__":
    main()
