"""Train Gaussian BC, full flow BC, and FQL with two mechanism ablations.

Current map reference: ai-notebooks@a9023afa71ebca097dffabf786d770534a16848c,
7.1-rl-technical-map.md section 6.2. FQL is a retained extension, not a current
implementation candidate. Pinned historical derivation:
ai-notebooks@16ff2bc193f898af62d9cc438a9a2a17cc1bb4bc,
7.4d-generative-policies-and-flow-q-learning.md sections 4-6 (removed from the
current curriculum).

Prerequisite: ../4.0_imitation_and_offline/1.0_prepare_dataset.py. All methods read the same
frozen multi-step mixed-quality data. FQL uses one parameter snapshot for critic,
flow matching and student losses; target twin Q is copied then softly updated.
"""

from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F

from dl_utils.deep_rl.checkpointing import load_checkpoint, save_checkpoint
from dl_utils.deep_rl.targets import frozen_parameters, soft_update
from dl_utils.policy_learning.checkpointing import fql_models, load_policy
from dl_utils.policy_learning.datasets import load_dataset
from dl_utils.policy_learning.evaluation import evaluate_fql
from dl_utils.policy_learning.sampling import integrate_flow
from dl_utils.training.experiment_reporting import create_run, save_report, write_json

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data/reinforcement_learning/mixed_control_v1"
OUTPUT_DIR = PROJECT_ROOT / "output/rl/generative_policies/fql_training"
SEEDS = (11, 29, 47)
METHODS = ("gaussian_bc", "flow_bc", "fql", "fql_no_q", "fql_independent_noise")
UPDATES = 600
BATCH_SIZE = 64
WIDTH = 64
LEARNING_RATE = 3e-4
GAMMA = 0.99
TAU = 0.005
DISTILLATION_ALPHA = 10.0
FLOW_STEPS = 10
TARGET_Q_AGGREGATION = "mean"
GAUSSIAN_STD = 0.2
EVALUATION_EPISODES = 10
SAVE_EVERY = 200
RESUME_FROM = {}


def main():
    torch.set_num_threads(1)
    if TARGET_Q_AGGREGATION not in ("mean", "min"):
        raise ValueError("Target aggregation must be explicitly mean or min.")
    dataset = load_dataset(DATA_DIR)
    config = {
        "seeds": SEEDS,
        "methods": METHODS,
        "updates": UPDATES,
        "batch_size": BATCH_SIZE,
        "width": WIDTH,
        "learning_rate": LEARNING_RATE,
        "gamma": GAMMA,
        "tau_per_optimizer_update": TAU,
        "distillation_alpha": DISTILLATION_ALPHA,
        "flow_steps": FLOW_STEPS,
        "target_q_aggregation": TARGET_Q_AGGREGATION,
        "actor_q_aggregation": "mean",
        "gaussian_std": GAUSSIAN_STD,
        "evaluation_episodes": EVALUATION_EPISODES,
        "dataset": DATA_DIR.relative_to(PROJECT_ROOT, walk_up=True).as_posix(),
        "selection": "last fixed update budget; no environment-assisted selection",
        "threads": 1,
        "torch_version": str(torch.__version__),
        "device": "cpu",
    }
    sources = [
        Path(__file__).resolve().relative_to(PROJECT_ROOT),
        Path("dl_utils/policy_learning/generative_networks.py"),
        Path("dl_utils/policy_learning/sampling.py"),
        Path("dl_utils/policy_learning/checkpointing.py"),
        Path("dl_utils/policy_learning/evaluation.py"),
        Path("dl_utils/policy_learning/demonstrations.py"),
        Path("dl_utils/deep_rl/networks.py"),
        Path("dl_utils/deep_rl/targets.py"),
        Path("dl_utils/deep_rl/checkpointing.py"),
        Path("dl_utils/deep_rl/environments.py"),
        Path("dl_utils/policy_learning/datasets.py"),
        Path("dl_utils/training/experiment_reporting.py"),
    ]
    output = create_run(OUTPUT_DIR, config, sources=sources, project_root=PROJECT_ROOT)
    metrics, return_curves, loss_curves = [], {}, {}
    for method in METHODS:
        returns, losses = [], []
        for seed in SEEDS:
            torch.manual_seed(seed)
            batch_rng = np.random.default_rng(seed)
            generator = torch.Generator().manual_seed(seed + 100)
            recipe = {
                "branch": "fql",
                "method": method,
                "seed": seed,
                "observation_dim": dataset.arrays["observations"].shape[-1],
                "action_dim": dataset.arrays["actions"].shape[-1],
                "width": WIDTH,
                "gamma": GAMMA,
                "tau": TAU,
                "distillation_alpha": DISTILLATION_ALPHA,
                "flow_steps": FLOW_STEPS,
                "target_q_aggregation": TARGET_Q_AGGREGATION,
                "actor_q_aggregation": "mean",
                "normalize_q_loss": False,
                "learning_rate": LEARNING_RATE,
                "batch_size": BATCH_SIZE,
                "gaussian_std": GAUSSIAN_STD,
                "dataset_collection": dataset.metadata["collection_record"],
            }
            models = fql_models(recipe)
            optimizer = torch.optim.Adam(
                [
                    parameter
                    for model in models.values()
                    for parameter in model.parameters()
                    if parameter.requires_grad
                ],
                lr=LEARNING_RATE,
            )
            history, components, start = [], [], 0
            if (method, seed) in RESUME_FROM:
                state = load_checkpoint(
                    RESUME_FROM[method, seed],
                    models=models,
                    optimizers={"joint": optimizer},
                    boundary="update",
                    rngs={"batch": batch_rng},
                )
                extra = state["extra"]
                if extra["recipe"] != recipe:
                    raise ValueError(
                        "Resume recipe must match all FQL/data/gradient choices."
                    )
                generator.set_state(extra["generator_state"])
                history, components, start = (
                    extra["history"],
                    extra["components"],
                    state["counters"]["updates"],
                )
            before = evaluate_fql(
                models,
                recipe,
                dataset.metadata,
                seed=seed + 9000,
                episodes=EVALUATION_EPISODES,
            )
            for name, model in models.items():
                if name != "target_critic":
                    model.train()
            run_dir = output / f"{method}_seed{seed}"
            run_dir.mkdir()
            started = perf_counter()
            for update in range(start, UPDATES):
                batch = dataset.sample(BATCH_SIZE, batch_rng)
                observations = torch.as_tensor(
                    dataset.normalize_observations(batch["observations"]),
                    dtype=torch.float32,
                )
                actions = torch.as_tensor(
                    dataset.normalize_actions(batch["actions"]), dtype=torch.float32
                )
                zero = torch.zeros(())
                critic_loss, flow_loss, distillation_loss, q_loss = (
                    zero,
                    zero,
                    zero,
                    zero,
                )
                if method == "gaussian_bc":
                    mean = models["policy"](observations)
                    loss = ((mean - actions).square() / (2 * GAUSSIAN_STD**2)).mean()
                else:
                    # Independent teacher: reward never enters the flow matching target.
                    noise = torch.randn(actions.shape, generator=generator)
                    time = torch.rand((BATCH_SIZE, 1), generator=generator)
                    interpolation = (1 - time) * noise + time * actions
                    velocity_target = actions - noise
                    predicted_velocity = models["teacher"](
                        observations, interpolation, time
                    )
                    flow_loss = F.mse_loss(predicted_velocity, velocity_target)
                    loss = flow_loss
                    if method != "flow_bc":
                        next_observations = torch.as_tensor(
                            dataset.normalize_observations(batch["next_observations"]),
                            dtype=torch.float32,
                        )
                        rewards = torch.as_tensor(batch["rewards"])[:, None]
                        mask = (
                            1
                            - torch.as_tensor(batch["terminated"], dtype=torch.float32)[
                                :, None
                            ]
                        )
                        # Current student generates next actions; the entire TD target is frozen.
                        with torch.no_grad():
                            next_noise = torch.randn(actions.shape, generator=generator)
                            next_actions = models["student"](
                                next_observations, next_noise
                            ).clamp(-1, 1)
                            target_qs = models["target_critic"](
                                next_observations, next_actions
                            )
                            next_q = (
                                target_qs.mean(dim=-1, keepdim=True)
                                if TARGET_Q_AGGREGATION == "mean"
                                else target_qs.min(dim=-1, keepdim=True).values
                            )
                            target = rewards + GAMMA * mask * next_q
                        qs = models["critic"](observations, actions)
                        critic_loss = (qs - target).square().mean()
                        # Full integration uses the SAME latent as the student, except the named ablation.
                        student_noise = torch.randn(actions.shape, generator=generator)
                        teacher_noise = (
                            torch.randn(actions.shape, generator=generator)
                            if method == "fql_independent_noise"
                            else student_noise
                        )
                        teacher_actions, _ = integrate_flow(
                            models["teacher"],
                            observations,
                            teacher_noise,
                            steps=FLOW_STEPS,
                        )
                        raw_student = models["student"](observations, student_noise)
                        distillation_loss = F.mse_loss(
                            raw_student, teacher_actions.detach()
                        )
                        # Freeze critic weights while retaining dQ/da; raw student is unclipped in distillation.
                        with frozen_parameters(models["critic"]):
                            actor_q = models["critic"](
                                observations, raw_student.clamp(-1, 1)
                            ).mean(dim=-1)
                            q_loss = -actor_q.mean()
                        actor_loss = (
                            DISTILLATION_ALPHA * distillation_loss
                            + (0 if method == "fql_no_q" else 1) * q_loss
                        )
                        loss = critic_loss + flow_loss + actor_loss
                # Joint one-snapshot update; all teacher labels and TD targets above are detached.
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                if method.startswith("fql"):
                    soft_update(models["target_critic"], models["critic"], TAU)
                history.append(float(loss.detach()))
                components.append(
                    {
                        "update": update + 1,
                        "critic": float(critic_loss.detach()),
                        "flow": float(flow_loss.detach()),
                        "distillation": float(distillation_loss.detach()),
                        "student_q": float(q_loss.detach()),
                    }
                )
                if (update + 1) % SAVE_EVERY == 0 or update + 1 == UPDATES:
                    save_checkpoint(
                        run_dir / "training.pth",
                        models=models,
                        optimizers={"joint": optimizer},
                        counters={"updates": update + 1},
                        boundary="update",
                        rngs={"batch": batch_rng},
                        extra={
                            "recipe": recipe,
                            "dataset_metadata": dataset.metadata,
                            "history": history,
                            "components": components,
                            "generator_state": generator.get_state(),
                            "resume": "offline optimizer-update boundary; fixed data; no environment interactions in optimization",
                        },
                    )
            training_seconds = perf_counter() - started
            reloaded, saved = load_policy(run_dir / "training.pth")
            after = evaluate_fql(
                reloaded,
                recipe,
                saved["dataset_metadata"],
                seed=seed + 9000,
                episodes=EVALUATION_EPISODES,
            )
            write_json(
                run_dir / "evaluation.json", {"before": before, "after_reload": after}
            )
            write_json(run_dir / "loss_components.json", components)
            metrics.append(
                {
                    "method": method,
                    "seed": seed,
                    "updates": UPDATES,
                    "training_seconds": training_seconds,
                    "before_return": before["mean_return"],
                    "after_return": after["mean_return"],
                    "new_training_environment_samples": 0,
                    "fixed_data_environment_samples": dataset.metadata[
                        "collection_environment_steps"
                    ],
                    "teacher_training_calls": UPDATES if method != "gaussian_bc" else 0,
                    "gaussian_training_calls": UPDATES
                    if method == "gaussian_bc"
                    else 0,
                    "training_call_unit": "batched module forward; examples per call=batch_size",
                    "teacher_integrator_calls": UPDATES * FLOW_STEPS
                    if method.startswith("fql")
                    else 0,
                    "student_training_calls": UPDATES * 2
                    if method.startswith("fql")
                    else 0,
                    "critic_training_calls": UPDATES * 3
                    if method.startswith("fql")
                    else 0,
                    "parameter_counts": {
                        name: sum(parameter.numel() for parameter in model.parameters())
                        for name, model in models.items()
                    },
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
        "independent_unit": "training seed; each score averages independent environment episodes",
        "selection": config["selection"],
        "data": "same frozen train trajectories across every method; validation/test excluded from gradients",
        "gradient_contract": "current student next action; target twinQ mean by default; actor twinQ mean; detached same-noise teacher; no entropy",
        "ablations": {
            "fql_no_q": "zero student Q coefficient, all other losses retained",
            "fql_independent_noise": "break latent correspondence only",
        },
    }
    save_report(
        output,
        return_curves,
        steps=np.array([0, UPDATES]),
        xlabel="Optimizer updates before frozen evaluation",
        ylabel="Mean independent real environment return",
        title="Fixed offline data: Gaussian BC, flow BC and FQL",
        metadata=protocol,
        name="returns",
    )
    save_report(
        output,
        loss_curves,
        steps=np.arange(1, UPDATES + 1),
        xlabel="Optimizer updates",
        ylabel="Own total objective (different scales)",
        title="Offline objectives; losses are not policy returns",
        metadata=protocol,
        name="training_losses",
    )
    print(f"Saved FQL training: {output.relative_to(PROJECT_ROOT, walk_up=True)}")


if __name__ == "__main__":
    main()
