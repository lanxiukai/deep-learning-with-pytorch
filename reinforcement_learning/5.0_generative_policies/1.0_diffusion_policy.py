"""Train temporal Diffusion Policy and Gaussian block BC on fixed detour demos.

Current A2 theory reference: ai-notebooks@a9023afa71ebca097dffabf786d770534a16848c,
A2-spatial-and-embodied-intelligence/A2.0a-diffusion-policy.md sections 1-3.
This embodied-action route is separate from the three RL electives in 7.1a.

Prerequisite: 0.0_prepare_demonstrations.py. All targets and optimizer updates
are visible below. Independent real closed-loop evaluation uses checkpoint
reloads and execution-window ablations; final checkpoints are budget-selected.
"""

from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F

from dl_utils.deep_rl.checkpointing import load_checkpoint, save_checkpoint
from dl_utils.policy_learning.checkpointing import diffusion_models, load_policy
from dl_utils.policy_learning.datasets import load_dataset
from dl_utils.policy_learning.demonstrations import demonstration_windows
from dl_utils.policy_learning.evaluation import evaluate_diffusion
from dl_utils.policy_learning.sampling import ActionDDPM
from dl_utils.training.experiment_reporting import create_run, save_report, write_json

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data/reinforcement_learning/detour_demonstrations_v1"
OUTPUT_DIR = PROJECT_ROOT / "output/rl/generative_policies/diffusion_policy_training"
SEEDS = (11, 29, 47)
METHODS = ("gaussian_bc", "diffusion_policy")
UPDATES = 400
BATCH_SIZE = 64
LEARNING_RATE = 1e-3
OBSERVATION_HORIZON = 2
PREDICTION_HORIZON = 8
EXECUTION_HORIZON = 3
DENOISING_STEPS = 24
WIDTH = 16
# 27,736 Gaussian parameters versus 27,826 U-Net parameters at the default windows.
GAUSSIAN_WIDTH = 154
GAUSSIAN_STD = 0.2
EVALUATION_EPISODES = 10
SAVE_EVERY = 200
# Optional mapping {(method, seed): checkpoint_path}; resumes offline update boundaries.
RESUME_FROM = {}


def main():
    torch.set_num_threads(1)
    dataset = load_dataset(DATA_DIR)
    observations, actions = demonstration_windows(
        dataset,
        observation_horizon=OBSERVATION_HORIZON,
        prediction_horizon=PREDICTION_HORIZON,
        split="train",
    )
    validation_observations, validation_actions = demonstration_windows(
        dataset,
        observation_horizon=OBSERVATION_HORIZON,
        prediction_horizon=PREDICTION_HORIZON,
        split="validation",
    )
    config = {
        "seeds": SEEDS,
        "methods": METHODS,
        "updates": UPDATES,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "observation_horizon": OBSERVATION_HORIZON,
        "prediction_horizon": PREDICTION_HORIZON,
        "execution_horizon": EXECUTION_HORIZON,
        "denoising_steps": DENOISING_STEPS,
        "width": WIDTH,
        "gaussian_std": GAUSSIAN_STD,
        "evaluation_episodes": EVALUATION_EPISODES,
        "gaussian_width": GAUSSIAN_WIDTH,
        "dataset": DATA_DIR.relative_to(PROJECT_ROOT, walk_up=True).as_posix(),
        "selection": "last fixed update budget; no environment-assisted selection",
        "threads": 1,
        "torch_version": str(torch.__version__),
        "device": "cpu",
    }
    sources = [
        Path(__file__).resolve().relative_to(PROJECT_ROOT),
        Path("dl_utils/policy_learning/demonstrations.py"),
        Path("dl_utils/policy_learning/generative_networks.py"),
        Path("dl_utils/policy_learning/sampling.py"),
        Path("dl_utils/policy_learning/checkpointing.py"),
        Path("dl_utils/policy_learning/evaluation.py"),
        Path("dl_utils/deep_rl/networks.py"),
        Path("dl_utils/deep_rl/targets.py"),
        Path("dl_utils/deep_rl/checkpointing.py"),
        Path("dl_utils/deep_rl/environments.py"),
        Path("dl_utils/policy_learning/datasets.py"),
        Path("dl_utils/training/experiment_reporting.py"),
    ]
    output = create_run(OUTPUT_DIR, config, sources=sources, project_root=PROJECT_ROOT)
    metrics, return_curves, loss_curves, window_curves = [], {}, {}, {}
    for method in METHODS:
        returns, losses = [], []
        for seed in SEEDS:
            torch.manual_seed(seed)
            batch_rng = np.random.default_rng(seed)
            generator = torch.Generator().manual_seed(seed + 100)
            recipe = {
                "branch": "diffusion",
                "method": method,
                "seed": seed,
                "observation_dim": observations.shape[-1],
                "action_dim": actions.shape[-1],
                "observation_horizon": OBSERVATION_HORIZON,
                "prediction_horizon": PREDICTION_HORIZON,
                "execution_horizon": EXECUTION_HORIZON,
                "denoising_steps": DENOISING_STEPS,
                "width": WIDTH if method == "diffusion_policy" else GAUSSIAN_WIDTH,
                "gaussian_std": GAUSSIAN_STD,
                "learning_rate": LEARNING_RATE,
                "batch_size": BATCH_SIZE,
                "deployment_weights": "current model; no EMA",
                "dataset_collection": dataset.metadata["collection_record"],
            }
            models = diffusion_models(recipe)
            policy = models["policy"]
            optimizer = torch.optim.Adam(policy.parameters(), lr=LEARNING_RATE)
            history, validation, start = [], [], 0
            if (method, seed) in RESUME_FROM:
                state = load_checkpoint(
                    RESUME_FROM[method, seed],
                    models=models,
                    optimizers={"policy": optimizer},
                    boundary="update",
                    rngs={"batch": batch_rng},
                )
                extra = state["extra"]
                if extra["recipe"] != recipe:
                    raise ValueError(
                        "Resume recipe must match the saved policy/data configuration."
                    )
                generator.set_state(extra["generator_state"])
                history, validation, start = (
                    extra["history"],
                    extra["validation"],
                    state["counters"]["updates"],
                )
            before = evaluate_diffusion(
                policy,
                recipe,
                dataset.metadata,
                seed=seed + 8000,
                episodes=EVALUATION_EPISODES,
                execution_horizon=EXECUTION_HORIZON,
            )
            policy.train()
            sampler = ActionDDPM(DENOISING_STEPS)
            started = perf_counter()
            run_dir = output / f"{method}_seed{seed}"
            run_dir.mkdir()
            for update in range(start, UPDATES):
                indices = batch_rng.integers(len(observations), size=BATCH_SIZE)
                condition = torch.as_tensor(observations[indices])
                clean = torch.as_tensor(actions[indices])
                if method == "diffusion_policy":
                    time = torch.randint(
                        DENOISING_STEPS, (BATCH_SIZE,), generator=generator
                    )
                    noise = torch.randn(clean.shape, generator=generator)
                    noisy = sampler.add_noise(clean, noise, time)
                    prediction = policy(noisy, time, condition)
                    loss = F.mse_loss(prediction, noise)
                else:
                    mean = policy(condition)
                    # Fixed diagonal Gaussian NLL, with the constant omitted.
                    loss = ((mean - clean).square() / (2 * GAUSSIAN_STD**2)).mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                history.append(float(loss.detach()))
                if (update + 1) % SAVE_EVERY == 0 or update + 1 == UPDATES:
                    validation_generator = torch.Generator().manual_seed(
                        seed + 50000 + update
                    )
                    with torch.no_grad():
                        val_condition = torch.as_tensor(
                            validation_observations[:BATCH_SIZE]
                        )
                        val_clean = torch.as_tensor(validation_actions[:BATCH_SIZE])
                        if method == "diffusion_policy":
                            val_time = torch.randint(
                                DENOISING_STEPS,
                                (len(val_clean),),
                                generator=validation_generator,
                            )
                            val_noise = torch.randn(
                                val_clean.shape, generator=validation_generator
                            )
                            val_loss = F.mse_loss(
                                policy(
                                    sampler.add_noise(val_clean, val_noise, val_time),
                                    val_time,
                                    val_condition,
                                ),
                                val_noise,
                            )
                        else:
                            val_loss = F.mse_loss(policy(val_condition), val_clean)
                    validation.append(
                        {"update": update + 1, "held_out_loss": float(val_loss)}
                    )
                    save_checkpoint(
                        run_dir / "training.pth",
                        models=models,
                        optimizers={"policy": optimizer},
                        counters={"updates": update + 1},
                        boundary="update",
                        rngs={"batch": batch_rng},
                        extra={
                            "recipe": recipe,
                            "dataset_metadata": dataset.metadata,
                            "history": history,
                            "validation": validation,
                            "generator_state": generator.get_state(),
                            "resume": "offline optimizer-update boundary; data fixed; no environment state needed",
                        },
                    )
            training_seconds = perf_counter() - started
            reloaded, saved = load_policy(run_dir / "training.pth")
            evaluations = {}
            for execution_horizon in sorted(
                {1, EXECUTION_HORIZON, PREDICTION_HORIZON - OBSERVATION_HORIZON + 1}
            ):
                evaluation = evaluate_diffusion(
                    reloaded["policy"],
                    recipe,
                    saved["dataset_metadata"],
                    seed=seed + 8000,
                    episodes=EVALUATION_EPISODES,
                    execution_horizon=execution_horizon,
                )
                evaluations[str(execution_horizon)] = evaluation
                window_curves.setdefault(
                    f"{method}: execute {execution_horizon}", []
                ).append([evaluation["mean_return"]])
            after = evaluations[str(EXECUTION_HORIZON)]
            write_json(
                run_dir / "evaluation.json",
                {"before": before, "after_reload_by_execution_horizon": evaluations},
            )
            metrics.append(
                {
                    "method": method,
                    "seed": seed,
                    "updates": UPDATES,
                    "training_seconds": training_seconds,
                    "parameters": sum(
                        parameter.numel() for parameter in policy.parameters()
                    ),
                    "training_policy_calls": UPDATES,
                    "validation_policy_calls": len(validation),
                    "training_policy_examples": UPDATES * BATCH_SIZE,
                    "new_training_environment_samples": 0,
                    "fixed_data_environment_samples": dataset.metadata[
                        "collection_environment_steps"
                    ],
                    "before_return": before["mean_return"],
                    "after_return": after["mean_return"],
                    "after_success_rate": after["success_rate"],
                    "validation": validation,
                }
            )
            returns.append([before["mean_return"], after["mean_return"]])
            losses.append(history)
        return_curves[method], loss_curves[method] = (
            np.asarray(returns),
            np.asarray(losses),
        )
    write_json(output / "run_metrics.json", metrics)
    protocol = {
        "independent_unit": "training seed; each scalar averages independent evaluation episodes",
        "selection": config["selection"],
        "gaussian_deployment": "fixed-variance Gaussian BC mean action block",
        "diffusion_deployment": "full stochastic DDPM reverse chain; no block averaging",
        "dataset_frozen": True,
    }
    save_report(
        output,
        return_curves,
        steps=np.array([0, UPDATES]),
        xlabel="Optimizer updates before frozen evaluation",
        ylabel="Mean real closed-loop return",
        title="Diffusion Policy and Gaussian block BC",
        metadata=protocol,
        name="returns",
    )
    save_report(
        output,
        loss_curves,
        steps=np.arange(1, UPDATES + 1),
        xlabel="Optimizer updates",
        ylabel="Own training objective (different scales)",
        title="Complete training trajectories; losses are not policy returns",
        metadata=protocol,
        name="training_losses",
    )
    save_report(
        output,
        {key: np.asarray(value) for key, value in window_curves.items()},
        steps=np.array([UPDATES]),
        xlabel="Optimizer updates before frozen evaluation",
        ylabel="Mean real closed-loop return",
        title="Execution window ablation at fixed prediction horizon",
        metadata=protocol,
        name="execution_windows",
    )
    print(
        f"Saved Diffusion Policy training: {output.relative_to(PROJECT_ROOT, walk_up=True)}"
    )


if __name__ == "__main__":
    main()
