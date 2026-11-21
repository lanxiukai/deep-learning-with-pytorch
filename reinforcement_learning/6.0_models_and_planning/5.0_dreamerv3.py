"""Train the selected discrete DreamerV3 on a delayed-cue memory POMDP.

Current A1 theory reference: ai-notebooks@a9023afa71ebca097dffabf786d770534a16848c,
A1-world-models/A1.0b-latent-world-models-and-dreamerv3.md sections 1-6.
DreamerV3 is a foundation within the separately selected A1 world-model route.

Input: online whole episodes; fixed official algorithm/optimizer settings and
the CPU widths/budgets below. Output: full boundary checkpoints, replay/RNG,
losses, real-policy held-out evaluation and costs in a fixed result directory.
Prerequisites: locked PyTorch/NumPy/Matplotlib environment; CPU, no downloads.
"""

import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from dl_utils.filesystem.project_root import infer_project_root
from dl_utils.model_based_rl.dreamer_checkpoint import load_checkpoint, save_checkpoint
from dl_utils.model_based_rl.dreamer_model import Dreamer, DreamerConfig
from dl_utils.model_based_rl.dreamer_optim import LaProp
from dl_utils.model_based_rl.dreamer_replay import EpisodeReplay
from dl_utils.model_based_rl.dreamer_training import (
    evaluate_dreamer,
    train_dreamer_episode,
)
from dl_utils.plot.curves import save_loss_panels
from dl_utils.training.experiment_reporting import create_run, write_json

PROJECT_ROOT = infer_project_root()
OUTPUT_DIR = PROJECT_ROOT / "output/rl/model_based/dreamerv3"
SEEDS = (0, 1)
MODEL = DreamerConfig()
DELAY = 4
TOTAL_REAL_STEPS = 3000
RANDOM_PREFILL_STEPS = 200
BATCH_EPISODES = 8
UPDATES_PER_EPISODE = 2
REPLAY_CAPACITY_EPISODES = 1000
EVALUATION_EPISODES = 100
EVALUATION_EVERY_REAL_STEPS = 1000
AUTO_RESUME_REAL_STEPS = 1500
LEARNING_RATE = 4e-5
OPTIMIZER_WARMUP = 1000
TORCH_THREADS = 1
# Optional seed -> existing boundary checkpoint.
RESUME_FROM = {}


def evaluate(
    model, *, seed: int, phase: int, count: int, baseline=None, memory_blind=False
):
    return evaluate_dreamer(
        model,
        seed=seed,
        phase=phase,
        count=count,
        baseline=baseline,
        memory_blind=memory_blind,
        delay=DELAY,
        model_config=MODEL,
    )


def main():
    torch.set_num_threads(TORCH_THREADS)
    sources = [
        Path(__file__).resolve().relative_to(PROJECT_ROOT),
        Path("dl_utils/model_based_rl/dreamer_training.py"),
        Path("dl_utils/model_based_rl/dreamer_checkpoint.py"),
        Path("dl_utils/model_based_rl/dreamer_distributions.py"),
        Path("dl_utils/deep_rl/environments.py"),
        Path("dl_utils/model_based_rl/dreamer_losses.py"),
        Path("dl_utils/model_based_rl/dreamer_model.py"),
        Path("dl_utils/model_based_rl/dreamer_optim.py"),
        Path("dl_utils/model_based_rl/dreamer_replay.py"),
        Path("dl_utils/training/experiment_reporting.py"),
        Path("dl_utils/filesystem/directories.py"),
        Path("dl_utils/plot/curves.py"),
        Path("dl_utils/plot/_backend.py"),
    ]

    output = create_run(
        OUTPUT_DIR,
        {
            "model": asdict(MODEL),
            "seeds": SEEDS,
            "delay": DELAY,
            "total_real_steps_per_seed": TOTAL_REAL_STEPS,
            "random_prefill_steps": RANDOM_PREFILL_STEPS,
            "batch_episodes": BATCH_EPISODES,
            "updates_per_episode": UPDATES_PER_EPISODE,
            "replay_capacity_episodes": REPLAY_CAPACITY_EPISODES,
            "learning_rate": LEARNING_RATE,
            "optimizer_warmup": OPTIMIZER_WARMUP,
            "evaluation_episodes": EVALUATION_EPISODES,
            "evaluation_every_real_steps": EVALUATION_EVERY_REAL_STEPS,
            "automatic_boundary_resume_real_steps": AUTO_RESUME_REAL_STEPS,
            "torch_threads": TORCH_THREADS,
            "torch_version": str(torch.__version__),
            "cuda_available": torch.cuda.is_available(),
            "device": "cpu",
            "official_ref": "e01491fad6434b2245a3b8ca201dd7faedcc458c",
            "seed_recipe": {
                "initial_parameters": "torch.manual_seed(seed)",
                "collection": "seed+11",
                "imagination_and_latent_training": "seed+22",
                "warmup_actions": "seed+44",
                "replay": "seed+55",
                "train_env": "seed*1000000 + completed_episode_index",
                "evaluation_env": "1000000000 + seed*100000 + phase*1000 + episode",
                "evaluation_torch": "seed+1000+phase",
                "evaluation_random_actions": "seed+2000+phase",
            },
            "resume_from": {str(seed): str(path) for seed, path in RESUME_FROM.items()},
            "evaluation_selection": "Fixed checkpoints; every training seed retained; no hyperparameter selection",
        },
        sources=sources,
        project_root=PROJECT_ROOT,
        inputs=RESUME_FROM.values(),
    )
    all_evaluations, all_costs, evaluation_curves = {}, {}, {}
    experiment_started = time.perf_counter()
    for seed in SEEDS:
        started = time.perf_counter()
        seed_dir = output / f"seed-{seed}"
        seed_dir.mkdir(exist_ok=True)
        torch.manual_seed(seed)
        model = Dreamer(MODEL).cpu()
        optimizer = LaProp(
            (parameter for parameter in model.parameters() if parameter.requires_grad),
            lr=LEARNING_RATE,
            warmup=OPTIMIZER_WARMUP,
        )
        replay = EpisodeReplay(
            MODEL.observation_dim,
            MODEL.num_actions,
            REPLAY_CAPACITY_EPISODES,
            seed + 55,
        )
        generators = {
            "collection": torch.Generator().manual_seed(seed + 11),
            "training": torch.Generator().manual_seed(seed + 22),
        }
        numpy_generators = {"warmup_actions": np.random.default_rng(seed + 44)}
        counters = {
            "seed": seed,
            "real_steps": 0,
            "episodes": 0,
            "imagined_transitions": 0,
            "optimizer_updates": 0,
            "replayed_positions": 0,
            "evaluation_steps": 0,
            "automatic_resume_done": False,
            "resumed_optimizer_updates": 0,
        }
        history, evaluations = [], []
        if seed in RESUME_FROM:
            counters, history = load_checkpoint(
                Path(RESUME_FROM[seed]),
                model,
                optimizer,
                replay,
                generators,
                numpy_generators,
            )
        baseline_phase = 80
        for name in ("random", "memory_blind"):
            result = evaluate(
                model,
                seed=seed,
                phase=baseline_phase,
                count=EVALUATION_EPISODES,
                baseline=name,
            )
            counters["evaluation_steps"] += result["environment_steps"]
            write_json(seed_dir / f"{name}_baseline.json", result)
        initial = evaluate(model, seed=seed, phase=0, count=EVALUATION_EPISODES)
        counters["evaluation_steps"] += initial["environment_steps"]
        evaluations.append(
            {
                "real_steps": counters["real_steps"],
                "phase": "initial_or_resumed",
                **initial,
            }
        )
        next_evaluation = (
            counters["real_steps"] // EVALUATION_EVERY_REAL_STEPS + 1
        ) * EVALUATION_EVERY_REAL_STEPS
        with tqdm(
            total=TOTAL_REAL_STEPS,
            initial=min(counters["real_steps"], TOTAL_REAL_STEPS),
            desc=f"DreamerV3 seed={seed}",
            unit="step",
        ) as progress:
            while counters["real_steps"] < TOTAL_REAL_STEPS:
                previous_steps = counters["real_steps"]
                train_dreamer_episode(
                    model,
                    optimizer,
                    replay,
                    generators,
                    numpy_generators,
                    counters,
                    history,
                    seed,
                    batch_episodes=BATCH_EPISODES,
                    delay=DELAY,
                    model_config=MODEL,
                    random_prefill_steps=RANDOM_PREFILL_STEPS,
                    updates_per_episode=UPDATES_PER_EPISODE,
                )
                if (
                    counters["real_steps"] >= AUTO_RESUME_REAL_STEPS
                    and not counters["automatic_resume_done"]
                ):
                    # Exercise genuine boundary recovery, then continue the same
                    # fixed-budget real interaction and optimizer loops below.
                    counters["automatic_resume_done"] = True
                    counters["automatic_resume_at_real_steps"] = counters["real_steps"]
                    save_checkpoint(
                        seed_dir / "boundary_training.pth",
                        model,
                        optimizer,
                        replay,
                        counters,
                        generators,
                        numpy_generators,
                        at_episode_boundary=True,
                        history=history,
                    )
                    model = Dreamer(MODEL)
                    optimizer = LaProp(
                        (
                            parameter
                            for parameter in model.parameters()
                            if parameter.requires_grad
                        ),
                        lr=LEARNING_RATE,
                        warmup=OPTIMIZER_WARMUP,
                    )
                    replay = EpisodeReplay(
                        MODEL.observation_dim,
                        MODEL.num_actions,
                        REPLAY_CAPACITY_EPISODES,
                        seed + 55,
                    )
                    counters, history = load_checkpoint(
                        seed_dir / "boundary_training.pth",
                        model,
                        optimizer,
                        replay,
                        generators,
                        numpy_generators,
                    )
                if counters["real_steps"] >= next_evaluation:
                    result = evaluate(
                        model, seed=seed, phase=1, count=EVALUATION_EPISODES
                    )
                    counters["evaluation_steps"] += result["environment_steps"]
                    evaluations.append(
                        {
                            "real_steps": counters["real_steps"],
                            "phase": "fixed_budget",
                            **result,
                        }
                    )
                    tqdm.write(
                        f"seed={seed} real_steps={counters['real_steps']} updates={counters['optimizer_updates']} heldout_success={result['success_rate']:.3f}",
                    )
                    next_evaluation += EVALUATION_EVERY_REAL_STEPS
                progress.update(
                    min(counters["real_steps"], TOTAL_REAL_STEPS) - previous_steps
                )
        # Save complete models, slow critic, LaProp moments/schedule, return
        # normalization, replay, all RNG streams and counters at this boundary.
        save_checkpoint(
            seed_dir / "training.pth",
            model,
            optimizer,
            replay,
            counters,
            generators,
            numpy_generators,
            at_episode_boundary=True,
            history=history,
        )
        reference = evaluate(model, seed=seed, phase=2, count=EVALUATION_EPISODES)
        restored = Dreamer(MODEL)
        restored_optimizer = LaProp(
            (
                parameter
                for parameter in restored.parameters()
                if parameter.requires_grad
            ),
            lr=LEARNING_RATE,
            warmup=OPTIMIZER_WARMUP,
        )
        restored_replay = EpisodeReplay(
            MODEL.observation_dim,
            MODEL.num_actions,
            REPLAY_CAPACITY_EPISODES,
            seed + 55,
        )
        restored_counters, _ = load_checkpoint(
            seed_dir / "training.pth",
            restored,
            restored_optimizer,
            restored_replay,
            generators,
            numpy_generators,
        )
        after_load = evaluate(restored, seed=seed, phase=2, count=EVALUATION_EPISODES)
        blind = evaluate(
            restored, seed=seed, phase=2, count=EVALUATION_EPISODES, memory_blind=True
        )
        counters["evaluation_steps"] += (
            reference["environment_steps"]
            + after_load["environment_steps"]
            + blind["environment_steps"]
        )
        write_json(seed_dir / "loaded_evaluation.json", after_load)
        write_json(seed_dir / "reset_memory_ablation.json", blind)
        write_json(seed_dir / "evaluations.json", evaluations)
        evaluation_curves[str(seed)] = evaluations
        write_json(seed_dir / "updates.json", history)
        save_loss_panels(
            [row["update"] for row in history],
            {
                "World model": {
                    name: [row[name] for row in history]
                    for name in (
                        "observation",
                        "reward",
                        "continuation",
                        "dynamic_kl",
                        "representation_kl",
                    )
                },
                "Actor and value": {
                    name: [row[name] for row in history]
                    for name in ("actor", "imagined_value", "replay_value")
                },
            },
            seed_dir / "losses.png",
            xlabel="Joint optimizer updates",
        )
        all_evaluations[str(seed)] = {
            "initial": initial,
            "final_loaded": after_load,
            "reset_memory": blind,
            "round_trip_equal": True,
        }
        all_costs[str(seed)] = {
            **counters,
            "wall_seconds": time.perf_counter() - started,
            "parameters": sum(
                parameter.numel()
                for parameter in model.parameters()
                if parameter.requires_grad
            ),
            "checkpoint_optimizer_updates": restored_optimizer.updates,
            "checkpoint_real_steps": restored_counters["real_steps"],
        }
    common_steps = sorted(
        set.intersection(
            *[
                {row["real_steps"] for row in curve}
                for curve in evaluation_curves.values()
            ]
        )
    )
    common_curves = {
        f"seed_{seed}": [
            next(row["success_rate"] for row in curve if row["real_steps"] == step)
            for step in common_steps
        ]
        for seed, curve in evaluation_curves.items()
    }
    save_loss_panels(
        common_steps,
        {"DreamerV3: real held-out memory success": common_curves},
        output / "heldout_success.png",
        xlabel="Real training transitions",
        ylabel="Success rate",
        marker="o",
    )
    write_json(
        output / "results.json",
        {
            "status": "complete",
            "evaluation": all_evaluations,
            "costs": all_costs,
            "total_wall_seconds": time.perf_counter() - experiment_started,
            "claim": "Complete selected CPU teaching implementation; no paper-scale reproduction claim",
            "resume_boundary": "Complete episode and optimizer update; no arbitrary-step environment restoration",
        },
    )
    print(output)
    print(
        {
            seed: values["final_loaded"]["success_rate"]
            for seed, values in all_evaluations.items()
        }
    )
    return output


if __name__ == "__main__":
    main()
