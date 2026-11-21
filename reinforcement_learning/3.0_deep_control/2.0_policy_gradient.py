"""7.3b. Compare full-return REINFORCE, a learned baseline, one-step AC and synchronous A2C.

A2C collects up to ROLLOUT_STEPS from each active environment before one joint
update. All four methods train on the same episode seeds and evaluation task.
"""

import time
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from dl_utils.deep_rl.checkpointing import load_checkpoint, save_checkpoint
from dl_utils.deep_rl.environments import DiscreteBalance
from dl_utils.deep_rl.evaluation import evaluate_policy, greedy_discrete
from dl_utils.deep_rl.networks import CategoricalActor, ValueNetwork
from dl_utils.deep_rl.policy_gradient import train_policy_gradient_batch
from dl_utils.filesystem.project_root import infer_project_root
from dl_utils.training.experiment_reporting import create_run, save_report, write_json

PROJECT_ROOT = infer_project_root()
OUTPUT_DIR = PROJECT_ROOT / "output/rl/deep_rl/policy_gradient_comparison"
SEEDS = (7, 19)
METHODS = ("reinforce", "reinforce_baseline", "ac_one_step", "a2c_sync")
NUM_ENVS = 4
ROLLOUT_STEPS = 5
NUM_EPISODES = 150
RESUME_EPISODES = 4
HORIZON = 80
HIDDEN_DIM = 64
GAMMA = 0.98
ACTOR_LR = 5e-4
VALUE_LR = 1e-3
VALUE_FIT_STEPS = 5
EVALUATION_EPISODES = 10
THEORY_REF = "197aa92a3a6387b0545ca938142d81e8105c3255"


def new_objects(method):
    actor = CategoricalActor(3, 3, HIDDEN_DIM)
    value = None if method == "reinforce" else ValueNetwork(3, HIDDEN_DIM)
    models: dict[str, torch.nn.Module] = {"actor": actor}
    optimizers = {"actor": torch.optim.Adam(actor.parameters(), lr=ACTOR_LR)}
    if value is not None:
        models["value"] = value
        optimizers["value"] = torch.optim.Adam(value.parameters(), lr=VALUE_LR)
    return actor, value, models, optimizers


def main():
    torch.set_num_threads(1)
    output = create_run(
        OUTPUT_DIR,
        {
            "theory_ref": THEORY_REF,
            "theory": "7.3b REINFORCE, baseline, one-step AC and synchronous multistep A2C",
            "seeds": SEEDS,
            "methods": METHODS,
            "episodes": NUM_EPISODES,
            "resume_episodes": RESUME_EPISODES,
            "horizon": HORIZON,
            "hidden_dim": HIDDEN_DIM,
            "gamma": GAMMA,
            "actor_lr": ACTOR_LR,
            "value_lr": VALUE_LR,
            "value_fit_steps": VALUE_FIT_STEPS,
            "evaluation_episodes": EVALUATION_EPISODES,
            "objective": "Initial-state discounted finite-task return; gamma^t time weights; MC loss sums within each episode",
            "baseline_timing": "Freeze prior value predictions before current return fitting; actor updated before critic fits current episode",
            "a2c_environments": NUM_ENVS,
            "a2c_fragment_steps": ROLLOUT_STEPS,
        },
        sources=[
            Path(__file__).resolve().relative_to(PROJECT_ROOT),
            Path("dl_utils/deep_rl/policy_gradient.py"),
            Path("dl_utils/deep_rl/evaluation.py"),
            Path("dl_utils/deep_rl/networks.py"),
            Path("dl_utils/deep_rl/__init__.py"),
            Path("dl_utils/deep_rl/environments.py"),
            Path("dl_utils/deep_rl/targets.py"),
            Path("dl_utils/deep_rl/checkpointing.py"),
            Path("dl_utils/classical_rl/tabular_updates.py"),
            Path("dl_utils/training/experiment_reporting.py"),
            Path("dl_utils/filesystem/directories.py"),
        ],
        project_root=PROJECT_ROOT,
    )
    histories, scores, records = {}, {}, []
    for method in METHODS:
        histories[method], scores[method] = [], []
        for seed in SEEDS:
            torch.manual_seed(seed)
            started = time.perf_counter()
            actor, value, models, optimizers = new_objects(method)
            factory = lambda: DiscreteBalance(HORIZON)
            initial = evaluate_policy(
                factory,
                greedy_discrete(actor),
                np.arange(EVALUATION_EPISODES) + seed * 100 + 800000,
                gamma=GAMMA,
            )
            actor.train()
            counters = {
                "episodes": 0,
                "environment_steps": 0,
                "updates": 0,
                "actor_updates": 0,
                "value_updates": 0,
            }
            run_dir = output / f"{method}_seed{seed}"
            run_dir.mkdir()
            returns, actor_losses, value_losses = [], [], []
            updates_at_restore = 0
            group_size = NUM_ENVS if method == "a2c_sync" else 1
            for phase_start, phase_size in (
                (0, NUM_EPISODES),
                (NUM_EPISODES, RESUME_EPISODES),
            ):
                for first in tqdm(
                    range(phase_start, phase_start + phase_size, group_size),
                    desc=f"{method} seed={seed}",
                    unit="batch",
                ):
                    last = min(first + group_size, phase_start + phase_size)
                    episode_seeds = range(seed * 10000 + first, seed * 10000 + last)
                    scores_batch, lengths, actor_batch, value_batch = (
                        train_policy_gradient_batch(
                            factory,
                            episode_seeds,
                            method,
                            actor,
                            value,
                            optimizers,
                            gamma=GAMMA,
                            rollout_steps=ROLLOUT_STEPS,
                            value_fit_steps=VALUE_FIT_STEPS,
                        )
                    )
                    returns.extend(scores_batch)
                    actor_losses.extend(actor_batch)
                    value_losses.extend(value_batch)
                    counters["episodes"] += len(lengths)
                    counters["environment_steps"] += int(lengths.sum())
                    counters["updates"] += len(actor_batch)
                    counters["actor_updates"] += len(actor_batch)
                    counters["value_updates"] += len(value_batch)
                if phase_start == 0:
                    save_checkpoint(
                        run_dir / "training.pth",
                        models=models,
                        optimizers=optimizers,
                        counters=counters,
                        boundary="episode",
                        extra={"method": method, "seed": seed},
                    )
                    actor, value, models, optimizers = new_objects(method)
                    restored = load_checkpoint(
                        run_dir / "training.pth",
                        models=models,
                        optimizers=optimizers,
                        boundary="episode",
                    )
                    counters = restored["counters"]
                    updates_at_restore = counters["updates"]
            save_checkpoint(
                run_dir / "final.pth",
                models=models,
                optimizers=optimizers,
                counters=counters,
                boundary="episode",
                extra={"method": method, "seed": seed},
            )
            actor, value, models, optimizers = new_objects(method)
            load_checkpoint(
                run_dir / "final.pth",
                models=models,
                optimizers=optimizers,
                boundary="episode",
            )
            final = evaluate_policy(
                factory,
                greedy_discrete(actor),
                np.arange(EVALUATION_EPISODES) + seed * 100 + 900000,
                gamma=GAMMA,
            )
            histories[method].append(returns)
            scores[method].append([float(final["returns"].mean())])
            np.savez_compressed(
                run_dir / "records.npz",
                allow_pickle=False,
                training_returns=returns,
                actor_losses=actor_losses,
                value_losses=value_losses,
                **{f"initial_{k}": v for k, v in initial.items()},
                **{f"final_{k}": v for k, v in final.items()},
            )
            records.append(
                {
                    "method": method,
                    "seed": seed,
                    **counters,
                    "resumed_updates": counters["updates"] - updates_at_restore,
                    "evaluation_steps": int(
                        initial["lengths"].sum() + final["lengths"].sum()
                    ),
                    "initial_mean": float(initial["returns"].mean()),
                    "loaded_final_mean": float(final["returns"].mean()),
                    "seconds": time.perf_counter() - started,
                }
            )
            print(records[-1], flush=True)
    save_report(
        output,
        {k: np.asarray(v) for k, v in histories.items()},
        steps=np.arange(1, NUM_EPISODES + RESUME_EPISODES + 1),
        xlabel="Complete training episodes",
        ylabel="Realized episode reward",
        title="Policy gradient with full, one-step and multistep returns",
        name="training",
    )
    save_report(
        output,
        {k: np.asarray(v) for k, v in scores.items()},
        steps=np.array([NUM_EPISODES + RESUME_EPISODES]),
        xlabel="Fixed episode budget including resumed phase",
        ylabel="Independent post-load greedy reward",
        title="Policy-gradient direct comparison",
        name="evaluation",
    )
    write_json(
        output / "protocol.json",
        {
            "status": "complete",
            "theory_ref": THEORY_REF,
            "torch": torch.__version__,
            "records": records,
            "seed_recipe": "torch=seed; episode reset=seed*10000+episode; independent initial/final evaluation=800000/900000+100*seed+episode",
            "baseline": "Prior value snapshot, never fitted to current episode before actor weights",
            "methods": {
                "ac_one_step": "One environment, one TD update per step (historically saved as a2c)",
                "a2c_sync": "One joint actor and critic update per batch of multistep fragments",
            },
            "training_budget": "Matched complete episodes; environment steps and optimizer updates recorded per run",
        },
    )
    print(output)
    return output


if __name__ == "__main__":
    main()
