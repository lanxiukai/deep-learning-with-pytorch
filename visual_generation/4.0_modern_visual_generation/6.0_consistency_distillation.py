"""Distill a frozen EDM teacher using stopped Heun pairs and an EMA target.

Training set: AFHQv2, 12,904 images (128x128 RGB; 3 classes).
Model size (default EDM teacher): 31.109 M total parameters (student only).

First train 2.0_edm.py, then set TEACHER_CHECKPOINT to its trained conditional
EDM weights. The teacher remains frozen during distillation.
"""

import copy
import json

import torch
from tqdm import tqdm

from dl_utils.diffusion import checkpoints
from dl_utils.diffusion.checkpoints import (
    checkpoint_reference,
    load_model,
    save_model,
    snapshot_checkpoint,
)
from dl_utils.diffusion.data import NUM_CLASSES, make_loader
from dl_utils.diffusion.edm import (
    ConsistencyModel,
    consistency_loss,
    edm_noise_grid,
    validate_edm_teacher,
)
from dl_utils.diffusion.training import TrainingRun
from dl_utils.filesystem.project_root import infer_project_root
from dl_utils.runtime.devices import try_gpu
from dl_utils.training.artifacts import TrainingMetrics
from dl_utils.training.ema import update_ema

# Paths and data
DATA_DIR = infer_project_root() / "data/afhqv2-128"
OUTPUT_DIR = infer_project_root() / "output/diffusion/consistency_distillation"
RESUME_FROM = None
TEACHER_CHECKPOINT = infer_project_root() / "output/diffusion/edm/latest.pth"
BATCH_SIZE = 16
NUM_WORKERS = 4
HORIZONTAL_FLIP = True
SEED = 42

# Training configuration
EPOCHS = 100
LEARNING_RATE = 2e-4
WEIGHT_DECAY = 0.0
EMA_DECAY = 0.999

# Algorithm configuration
INTERVALS = 80
PAIR_SOLVER = "heun"  # Set to euler for the teacher-pair ablation.
SIGMA_MIN = 0.002
SIGMA_MAX = 80.0
RHO = 7.0


def main():
    torch.manual_seed(SEED)
    device = try_gpu()
    teacher, teacher_state = load_model(TEACHER_CHECKPOINT, device)
    loader = make_loader(
        root=DATA_DIR,
        num_workers=NUM_WORKERS,
        augment=HORIZONTAL_FLIP,
        batch_size=BATCH_SIZE,
    )
    validate_edm_teacher(
        teacher,
        teacher_state,
        num_classes=NUM_CLASSES,
        classes=getattr(loader.dataset, "classes", None),
    )
    if PAIR_SOLVER not in ("euler", "heun"):
        raise ValueError("PAIR_SOLVER must be euler or heun.")
    if not isinstance(INTERVALS, int) or INTERVALS < 1:
        raise ValueError("INTERVALS must be positive.")
    teacher_reference = checkpoint_reference(TEACHER_CHECKPOINT, teacher_state)
    model = ConsistencyModel(
        teacher.network.config(),
        sigma_min=SIGMA_MIN,
        sigma_max=SIGMA_MAX,
        rho=RHO,
        sigma_data=teacher.sigma_data,
    ).to(device)
    model.network.load_state_dict(teacher.network.state_dict())
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    grid = edm_noise_grid(
        INTERVALS + 1, device, sigma_min=SIGMA_MIN, sigma_max=SIGMA_MAX, rho=RHO
    )[:-1].flip(0)
    recipe = {
        "task": "consistency_distillation",
        "data": checkpoints.data_config(root=DATA_DIR, augment=HORIZONTAL_FLIP),
        "conditional": True,
        "model_config": model.config(),
        "teacher_reference": teacher_reference,
        "seed": SEED,
        "batch_size": BATCH_SIZE,
        "num_workers": NUM_WORKERS,
        "horizontal_flip": HORIZONTAL_FLIP,
        "optimizer": {
            "name": "AdamW",
            "lr": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
        },
        "ema_decay": EMA_DECAY,
        "target": "inference EMA; updated after each student optimizer step",
        "pair_solver": PAIR_SOLVER,
        "training_sigmas": grid.tolist(),
        "interval_sampling": "uniform",
        "distance": "pixel MSE over coordinates, then examples",
        "interval_weight": 1.0,
        "classifier_free_guidance": False,
    }
    snapshot_checkpoint(
        TEACHER_CHECKPOINT, OUTPUT_DIR / "teacher.pth", expected=teacher_reference
    )
    run = TrainingRun(
        OUTPUT_DIR,
        models={"model": model, "ema": ema},
        optimizers={"optimizer": optimizer},
        recipe=recipe,
        resume_from=RESUME_FROM,
    )
    metrics = TrainingMetrics(run.training_dir, {"Consistency MSE": ["mse"]})
    run.restore_metrics(metrics)
    step = run.state.get("step", 0)
    interval_history = run.state.get("interval_history", [])
    with tqdm(
        total=max(0, EPOCHS - run.start_epoch) * len(loader),
        desc=f"Epoch 1/{EPOCHS}",
        unit="batch",
        dynamic_ncols=True,
    ) as progress:
        for epoch in range(run.start_epoch + 1, EPOCHS + 1):
            model.train()
            progress.set_description(f"Epoch {epoch}/{EPOCHS}", refresh=False)
            metrics.reset()
            interval_sums = torch.zeros(INTERVALS, dtype=torch.float64)
            interval_counts = torch.zeros(INTERVALS, dtype=torch.long)
            teacher_image_nfe = 0
            for images, labels in loader:
                images, labels = images.to(device), labels.to(device)
                losses, details = consistency_loss(
                    model,
                    ema,
                    teacher,
                    images,
                    labels,
                    intervals=INTERVALS,
                    solver=PAIR_SOLVER,
                    return_details=True,
                )
                loss = losses.mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                update_ema(ema, model, EMA_DECAY)
                step += 1
                indices = details["interval"].cpu()
                interval_sums.scatter_add_(0, indices, losses.detach().double().cpu())
                interval_counts += torch.bincount(indices, minlength=INTERVALS)
                teacher_image_nfe += details["teacher_nfe"] * len(images)
                metrics.update(len(images), mse=loss)
                progress.set_postfix(metrics.postfix("mse"), refresh=False)
                progress.update(1)
            save_model(
                OUTPUT_DIR / "latest.pth",
                ema,
                "consistency",
                data_root=DATA_DIR,
                augment=HORIZONTAL_FLIP,
                algorithm=recipe,
                teacher_reference=teacher_reference,
                teacher_checkpoint="teacher.pth",
            )
            metrics.save(epoch)
            interval_history.append(
                {
                    "epoch": epoch,
                    "sigmas": grid.tolist(),
                    "mse": [
                        float(total / count) if count else None
                        for total, count in zip(
                            interval_sums, interval_counts, strict=True
                        )
                    ],
                    "examples": interval_counts.tolist(),
                    "teacher_image_nfe": teacher_image_nfe,
                }
            )
            (run.training_dir / "interval_metrics.json").write_text(
                json.dumps(interval_history, indent=2) + "\n"
            )
            run.save(
                epoch, metrics=metrics, step=step, interval_history=interval_history
            )


if __name__ == "__main__":
    main()
