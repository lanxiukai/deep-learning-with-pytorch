"""Compare clipped and ordinary probability-ratio updates on CartPole-v1.

Rollouts retain real successors and both end masks for GAE. The training curve
counts physical failures per 1,000 sampled steps. Save and load at update
boundaries, resume from a fresh reset, then evaluate in independent environments.
Each method starts from matched networks and collects its own fresh on-policy
rollouts. The only update difference is clipping the probability-ratio surrogate.
After each rollout update, score the same sampled actions with both surrogates.
"""

import time
from functools import partial
from itertools import product

import numpy as np
import torch
from tqdm import tqdm

from dl_utils.deep_rl.environments import CartPole
from dl_utils.deep_rl.experiment_support import (
    evaluate_policy,
    greedy_discrete,
    load_checkpoint,
    save_checkpoint,
)
from dl_utils.deep_rl.networks import CategoricalActor, ValueNetwork
from dl_utils.deep_rl.ppo import update_ppo_rollout
from dl_utils.deep_rl.sampling import collect_ppo_rollout
from dl_utils.filesystem.project_root import infer_project_root
from dl_utils.training.experiment_reporting import create_run, save_report, write_json

PROJECT_ROOT = infer_project_root()
OUTPUT_DIR = PROJECT_ROOT / "output/rl/deep_rl/ppo"
SEEDS = (7, 19)
NUM_ROLLOUTS = 40
RESUME_ROLLOUTS = 2
ROLLOUT_STEPS = 256
EPOCHS = 4
MINIBATCH_SIZE = 64
MAX_EPISODE_STEPS = CartPole.default_max_episode_steps
HIDDEN_DIM = 64
GAMMA = 0.98
TRACE_DECAY = 0.95
CLIP_RATIO = 0.2
ACTOR_LR = 3e-4
VALUE_LR = 1e-3
ENTROPY_COEFFICIENT = 0.005
EVALUATION_EPISODES = 10
VARIANTS = {"ppo_clip": "PPO", "unclipped_ratio": "Unclipped ratio"}
TRAINING_METRIC = {
    "name": "failures_per_1000_steps",
    "definition": "Each rollout counts terminated transitions and scales by 1,000 divided by the number of sampled steps.",
}
OPTIMIZATION_METRICS = {
    "actor_loss_with_entropy": "Negative mean surrogate minus entropy coefficient times mean categorical entropy",
    "value_half_mse": "Half mean squared error against frozen raw-GAE-plus-old-value labels",
    "sampled_log_ratio_mean": "Mean old_log_prob minus current_log_prob on sampled old actions; may be negative and is not exact categorical KL",
    "ratio_outside_clip_fraction": "Fraction with abs(ratio-1)>clip_ratio in either method; not the fraction of zero-gradient samples",
    "categorical_entropy": "Mean categorical entropy over current minibatch states",
    "active_surrogate_clip_fraction": "Fraction limited by the signed surrogate clip: positive advantage above upper bound or negative advantage below lower bound; zero for the unclipped method",
}


def new_objects():
    actor = CategoricalActor(CartPole.observation_dim, CartPole.num_actions, HIDDEN_DIM)
    value = ValueNetwork(CartPole.observation_dim, HIDDEN_DIM)
    models = {"actor": actor, "value": value}
    optimizers = {
        "actor": torch.optim.Adam(actor.parameters(), lr=ACTOR_LR),
        "value": torch.optim.Adam(value.parameters(), lr=VALUE_LR),
    }
    return actor, value, models, optimizers


def main():
    torch.set_num_threads(1)
    output = create_run(
        OUTPUT_DIR,
        {
            "coverage": "Matched PPO-Clip versus ordinary unclipped probability-ratio surrogate",
            "environment": CartPole.env_id,
            "max_episode_steps": MAX_EPISODE_STEPS,
            "variants": VARIANTS,
            "comparison": "Only the ratio surrogate is clipped or left unclipped; matched initialization and fixed hyperparameters, independent fresh on-policy collection after every rollout update",
            "seeds": SEEDS,
            "rollouts": NUM_ROLLOUTS,
            "resume_rollouts": RESUME_ROLLOUTS,
            "rollout_steps": ROLLOUT_STEPS,
            "epochs": EPOCHS,
            "minibatch_size": MINIBATCH_SIZE,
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
            "paired_surrogates": "Post-update clipped and unclipped terms on the same rollout actions, old log probabilities and frozen actor advantages",
            "critic_labels": "Raw frozen GAE + old value before actor-only advantage normalization",
            "advantage_normalization": "Mean and population standard deviation over one complete rollout, fixed for all minibatch epochs",
            "training_metric": TRAINING_METRIC,
            "optimization_metrics": OPTIMIZATION_METRICS,
            "optimization_metric_timing": "Each row is evaluated before that minibatch's actor/value optimizer steps, in rollout/epoch/minibatch order",
        },
        project_root=PROJECT_ROOT,
    )
    curves = {label: [] for label in VARIANTS.values()}
    scores = {label: [] for label in VARIANTS.values()}
    discounted_scores = {label: [] for label in VARIANTS.values()}
    records = []
    factory = partial(CartPole, max_episode_steps=MAX_EPISODE_STEPS)
    for variant, seed in product(VARIANTS, SEEDS):
        # Restart both network and sampling RNGs; methods never share later data.
        started = time.perf_counter()
        torch.manual_seed(seed)
        shuffle_rng = np.random.default_rng(seed + 3000)
        rngs = {"minibatches": shuffle_rng}
        actor, value, models, optimizers = new_objects()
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
        batches, metrics, failure_curve = [], [], []
        updates_at_restore = 0
        for rollout in tqdm(
            range(NUM_ROLLOUTS + RESUME_ROLLOUTS),
            desc=f"PPO {variant} seed={seed}",
            unit="rollout",
        ):
            env, observation, batch = collect_ppo_rollout(
                env,
                observation,
                factory,
                actor,
                value,
                counters,
                seed=seed,
                rollout_steps=ROLLOUT_STEPS,
                reset_at_end=rollout + 1
                in (NUM_ROLLOUTS, NUM_ROLLOUTS + RESUME_ROLLOUTS),
            )
            rollout_record, update_metrics = update_ppo_rollout(
                batch,
                actor,
                value,
                optimizers,
                shuffle_rng,
                variant=variant,
                clip_ratio=CLIP_RATIO,
                entropy_coefficient=ENTROPY_COEFFICIENT,
                epochs=EPOCHS,
                gamma=GAMMA,
                minibatch_size=MINIBATCH_SIZE,
                trace_decay=TRACE_DECAY,
            )
            batches.append(rollout_record)
            metrics.extend(update_metrics)
            failures = batch["terminated"].sum().item()
            failure_curve.append(1000 * failures / len(batch["terminated"]))
            counters["updates"] += len(update_metrics)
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
            if rollout % 10 == 0:
                tqdm.write(
                    f"{variant} seed{seed}, rollout {rollout + 1}, "
                    f"{failure_curve[-1]:.1f} failures per 1,000 sampled steps"
                )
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
        curves[VARIANTS[variant]].append(failure_curve)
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
        ylabel="Failures per 1,000 sampled steps",
        title="CartPole-v1 training with clipped and unclipped ratio updates",
        metadata=TRAINING_METRIC,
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
            "torch": torch.__version__,
            "records": records,
            "variants": VARIANTS,
            "comparison": "Identical initialization and budgets; each method collects fresh data from its own latest policy, not a shared reused dataset",
            "evaluation_gamma": GAMMA,
            "evaluation_action_rule": "Independent seeded environments, frozen loaded actor, greedy categorical action",
            "return_metrics": "initial_mean and loaded_final_mean are aliases of the corresponding undiscounted means. Discounted means use the training gamma.",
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
