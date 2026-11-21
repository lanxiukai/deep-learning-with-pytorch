"""PETS: learn probability ensembles from real data, then replan with TSinf/CEM.

Current A1 reference: ai-notebooks@a9023afa71ebca097dffabf786d770534a16848c,
A1-world-models/A1.0a-model-learning-and-planning.md sections 1-4.
The reference owns shared modeling/MPC/CEM; PETS remains a teaching extension,
separate from the three RL electives in 7.1a.

Known reward/termination functions are used; true transition_fn is never queried
by planning. A final frozen model compares CEM with matched-particle-budget
random shooting. Fresh checkpoint restoration performs further real/model
updates at an explicit collector boundary before independent real evaluation.
CEM executes the best scored sequence from its final population, rather than
the unscored fitted mean; each real step executes only its first action.
"""

from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from tqdm import tqdm

from dl_utils.deep_rl.checkpointing import load_checkpoint, save_checkpoint
from dl_utils.deep_rl.environments import ContinuousControl
from dl_utils.model_based_rl.ensemble import ProbabilisticEnsemble
from dl_utils.model_based_rl.pets_training import (
    evaluate_pets_controller,
    select_pets_action,
    train_pets_phase,
)
from dl_utils.training.experiment_reporting import create_run, save_report, write_json

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "output/rl/model_based/pets"
SEEDS = (17, 31)
REAL_STEPS = 600
RESUME_STEPS = 30
HORIZON = 30
WARMUP = 90
ENSEMBLE_MEMBERS = 3
WIDTH = 64
MODEL_LR = 1e-3
MODEL_UPDATES = 30
MODEL_BATCH_SIZE = 64
REFIT_EVERY = 30
PLANNING_HORIZON = 5
CANDIDATES = 16
PARTICLES = 6
CEM_ITERATIONS = 3
ELITES = 4
CEM_SMOOTHING = 0.25
MIN_VARIANCE_FRACTION = 1e-3
GAMMA = 0.98
EVALUATION_EPISODES = 5
RECORD_EVERY = 30


def new_objects():
    dynamics = ProbabilisticEnsemble(4, 2, members=ENSEMBLE_MEMBERS, width=WIDTH)
    optimizers = {
        f"member{index}": torch.optim.Adam(member.parameters(), lr=MODEL_LR)
        for index, member in enumerate(dynamics.members)
    }
    return {"dynamics": dynamics}, optimizers


def plan_action(dynamics, task, observation, *, method, generator):
    return select_pets_action(
        dynamics,
        task,
        observation,
        method=method,
        generator=generator,
        planning_horizon=PLANNING_HORIZON,
        cem_iterations=CEM_ITERATIONS,
        candidate_count=CANDIDATES,
        particles=PARTICLES,
        gamma=GAMMA,
        elite_count=ELITES,
        cem_smoothing=CEM_SMOOTHING,
        min_variance_fraction=MIN_VARIANCE_FRACTION,
    )


def evaluate_controller(dynamics, *, method, seed):
    return evaluate_pets_controller(
        dynamics,
        method=method,
        seed=seed,
        plan_action=plan_action,
        evaluation_episodes=EVALUATION_EPISODES,
        horizon=HORIZON,
    )


def main():
    torch.set_num_threads(1)
    config = {
        "seeds": SEEDS,
        "real_steps": REAL_STEPS,
        "resumed_real_steps": RESUME_STEPS,
        "horizon": HORIZON,
        "warmup": WARMUP,
        "ensemble_members": ENSEMBLE_MEMBERS,
        "width": WIDTH,
        "model_lr": MODEL_LR,
        "model_updates_per_member_per_refit": MODEL_UPDATES,
        "model_batch_size": MODEL_BATCH_SIZE,
        "refit_every_real_steps": REFIT_EVERY,
        "planning_horizon": PLANNING_HORIZON,
        "candidates_per_cem_iteration": CANDIDATES,
        "particles": PARTICLES,
        "cem_iterations": CEM_ITERATIONS,
        "elites": ELITES,
        "cem_smoothing_old_weight": CEM_SMOOTHING,
        "cem_action_selection": "best scored sequence in final population; execute first action",
        "minimum_variance_half_range_fraction": MIN_VARIANCE_FRACTION,
        "gamma": GAMMA,
        "evaluation_episodes": EVALUATION_EPISODES,
        "normalization": "real training trajectories only; episode_id%5==0 held out",
        "propagation": "TSinf, fixed balanced member per particle; Gaussian aleatoric noise",
        "warm_start": False,
        "known": ["reward", "true termination"],
        "torch_version": str(torch.__version__),
        "threads": 1,
        "seed_recipe": "Torch init=seed; collection PCG64=seed+100; member bootstrap PCG64=seed+1000+j; planning Torch=seed+2000",
    }
    sources = [
        Path(__file__).resolve().relative_to(PROJECT_ROOT),
        Path("dl_utils/model_based_rl/pets_training.py"),
        Path("dl_utils/model_based_rl/ensemble.py"),
        Path("dl_utils/model_based_rl/planning.py"),
        Path("dl_utils/deep_rl/environments.py"),
        Path("dl_utils/deep_rl/networks.py"),
        Path("dl_utils/deep_rl/checkpointing.py"),
        Path("dl_utils/training/experiment_reporting.py"),
        Path("dl_utils/filesystem/directories.py"),
    ]
    output = create_run(OUTPUT_DIR, config, sources=sources, project_root=PROJECT_ROOT)
    scores, training_curves, metrics = {}, [], []
    for seed in SEEDS:
        torch.manual_seed(seed)
        rngs = {
            "collection": np.random.default_rng(seed + 100),
            **{
                f"bootstrap{member}": np.random.default_rng(seed + 1000 + member)
                for member in range(ENSEMBLE_MEMBERS)
            },
        }
        generator = torch.Generator().manual_seed(seed + 2000)
        models, optimizers = new_objects()
        dynamics = models["dynamics"]
        task = ContinuousControl(HORIZON)
        observation = task.reset(seed * 100000)
        counters = {
            "real_steps": 0,
            "episodes": 0,
            "model_refits": 0,
            "model_updates": 0,
            "model_samples": 0,
            "model_forward_calls": 0,
            "candidate_sequences": 0,
            "particle_trajectories": 0,
            "planning_iterations": 0,
            "collector_cutoffs": 0,
        }
        data = {
            name: []
            for name in (
                "obs",
                "actions",
                "rewards",
                "next_obs",
                "terminated",
                "truncated",
                "episode_ids",
                "environment_truncated",
                "collector_cutoff",
            )
        }
        diagnostics, losses, bootstrap_indices = [], [], {}
        run_dir = output / f"seed{seed}"
        run_dir.mkdir()
        started = perf_counter()
        restored_updates = 0
        with tqdm(
            total=REAL_STEPS + RESUME_STEPS, desc=f"PETS seed={seed}", unit="step"
        ) as progress:
            for phase, boundary in enumerate((REAL_STEPS, REAL_STEPS + RESUME_STEPS)):
                task, observation = train_pets_phase(
                    task,
                    observation,
                    dynamics,
                    optimizers,
                    rngs,
                    generator,
                    counters,
                    data,
                    diagnostics,
                    losses,
                    bootstrap_indices,
                    plan_action,
                    seed,
                    boundary,
                    horizon=HORIZON,
                    model_batch_size=MODEL_BATCH_SIZE,
                    model_updates=MODEL_UPDATES,
                    planning_horizon=PLANNING_HORIZON,
                    refit_every=REFIT_EVERY,
                    warmup=WARMUP,
                    on_steps_complete=progress.update,
                )
                checkpoint = run_dir / ("training.pth" if phase == 0 else "final.pth")
                save_checkpoint(
                    checkpoint,
                    models=models,
                    optimizers=optimizers,
                    counters=counters,
                    boundary="episode",
                    rngs=rngs,
                    extra={
                        "config": config,
                        "real_data": {
                            name: np.asarray(values) for name, values in data.items()
                        },
                        "diagnostics": diagnostics,
                        "losses": losses,
                        "bootstrap_indices": bootstrap_indices,
                        "planning_generator_state": generator.get_state(),
                        "resume": "new seeded real episode after collector boundary; optimizer/model/data/RNG restored",
                    },
                )
                # Fresh objects demonstrate actual save/load before resumed model and real updates.
                models, optimizers = new_objects()
                restored = load_checkpoint(
                    checkpoint,
                    models=models,
                    optimizers=optimizers,
                    boundary="episode",
                    rngs=rngs,
                )
                dynamics = models["dynamics"].requires_grad_(False).eval()
                counters = restored["counters"]
                extra = restored["extra"]
                data = {name: list(array) for name, array in extra["real_data"].items()}
                diagnostics, losses, bootstrap_indices = (
                    extra["diagnostics"],
                    extra["losses"],
                    extra["bootstrap_indices"],
                )
                generator.set_state(extra["planning_generator_state"])
                if phase == 0:
                    restored_updates = counters["model_updates"]
                    task = ContinuousControl(HORIZON)
                    observation = task.reset(seed * 100000 + counters["episodes"])
        training_seconds = perf_counter() - started
        evaluations = {
            method: evaluate_controller(dynamics, method=method, seed=seed + 70000)
            for method in ("cem", "random_shooting", "random", "expert")
        }
        for method, evaluation in evaluations.items():
            scores.setdefault(method, []).append([evaluation["mean_return"]])
        rewards = np.asarray(data["rewards"])
        training_curves.append(
            rewards[: len(rewards) // RECORD_EVERY * RECORD_EVERY]
            .reshape(-1, RECORD_EVERY)
            .mean(axis=1)
        )
        np.savez_compressed(
            run_dir / "real_transitions.npz",
            allow_pickle=False,
            **{name: np.asarray(values) for name, values in data.items()},
        )
        write_json(run_dir / "model_diagnostics.json", diagnostics)
        write_json(run_dir / "model_losses.json", losses)
        write_json(run_dir / "evaluations.json", evaluations)
        metrics.append(
            {
                "seed": seed,
                **counters,
                "resumed_model_updates": counters["model_updates"] - restored_updates,
                "training_seconds": training_seconds,
                "evaluation_environment_steps": sum(
                    row["real_steps"]
                    for evaluation in evaluations.values()
                    for row in evaluation["episodes"]
                ),
                "frozen_returns": {
                    method: evaluation["mean_return"]
                    for method, evaluation in evaluations.items()
                },
                "final_validation": diagnostics[-1]["after_refit"],
            }
        )
    write_json(output / "run_metrics.json", metrics)
    save_report(
        output,
        {method: np.asarray(value) for method, value in scores.items()},
        steps=np.array([REAL_STEPS + RESUME_STEPS]),
        xlabel="Real training steps before frozen-model evaluation",
        ylabel="Mean independent real return",
        title="PETS CEM and matched-model random shooting",
        metadata={
            "comparison": "same frozen probability ensemble for both planners; equal nominal particle-model sample budget",
            "random_shooting_candidates": CANDIDATES * CEM_ITERATIONS,
            "cem_action_selection": "best scored sequence in final population; execute first action",
            "max_model_samples_per_decision": CANDIDATES
            * CEM_ITERATIONS
            * PARTICLES
            * PLANNING_HORIZON,
            "references": "random and analytic expert use no learned model",
            "selection": "final fixed real budget",
        },
        name="frozen_returns",
    )
    save_report(
        output,
        {"PETS real training": np.asarray(training_curves)},
        steps=np.arange(1, len(training_curves[0]) + 1) * RECORD_EVERY,
        xlabel="Real training steps",
        ylabel=f"Mean reward in each {RECORD_EVERY}-step window",
        title="PETS real interaction record",
        metadata={
            "window": "disjoint; unsmoothed",
            "warmup_real_steps": WARMUP,
            "resume_real_steps": RESUME_STEPS,
        },
        name="training_rewards",
    )
    print(f"Saved PETS: {output.relative_to(PROJECT_ROOT, walk_up=True)}")


if __name__ == "__main__":
    main()
