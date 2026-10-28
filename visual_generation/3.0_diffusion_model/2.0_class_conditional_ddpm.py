"""Learn a class-conditional DDPM and its null branch for classifier-free guidance.

Training set: AFHQv2, 12,904 images (128x128 RGB; 3 classes).
Model size (default): 31.109 M total parameters.

Each epoch saves ema.pth, training.pth and training/metrics.{csv,png}.
Before training, training/noise_schedule.png records the diffusion coefficients.
Training MSE is grouped by timestep, conditioning branch and retained class.
EMA previews and fixed-batch validation are disabled by default. A positive
PREVIEW_EVERY_EPOCHS enables both at the first/last epoch and that interval.
Class-row previews share fixed noise; validation measures conditional noise MSE.
RESUME_FROM restores full state and resumes from the next epoch.
"""

import copy

import torch
import torch.nn.functional as F
from tqdm import tqdm

from dl_utils.diffusion.checkpoints import save_model
from dl_utils.diffusion.data import CLASSES, NUM_CLASSES, make_loader
from dl_utils.diffusion.ddpm import GaussianDiffusion, drop_class_labels
from dl_utils.diffusion.reporting import save_noise_schedule, update_time_bins
from dl_utils.diffusion.unet import DiffusionUNet
from dl_utils.filesystem.project_root import infer_project_root
from dl_utils.plot.images import save_image_row_grid
from dl_utils.runtime.devices import try_gpu
from dl_utils.runtime.randomness import set_seed
from dl_utils.training.artifacts import TrainingMetrics
from dl_utils.training.ema import update_ema
from dl_utils.training.session import TrainingSession

PROJECT_ROOT = infer_project_root()
DATA_DIR = PROJECT_ROOT / "data/afhqv2-128"
OUTPUT_DIR = PROJECT_ROOT / "output/diffusion/class_conditional_ddpm"

# Data configuration
IMAGE_SIZE = 128
BATCH_SIZE = 16
NUM_WORKERS = 4
HORIZONTAL_FLIP = True
SEED = 42

# Training configuration
EPOCHS = 100
LEARNING_RATE = 2e-4
# Keep 2e-4 through epoch 90; apply the factor from epoch 91 onward.
LR_DECAY_EPOCH = 90
LR_DECAY_FACTOR = 0.25
WEIGHT_DECAY = 0.0
EMA_DECAY = 0.999
# Optional: resume from OUTPUT_DIR / "training.pth".
RESUME_FROM = None

# Fixed linear noise schedule, matching the unconditional DDPM lesson.
NUM_DIFFUSION_STEPS = 850
BETA_START = 1e-4
BETA_END = 0.017

# Classifier-free guidance training configuration.
LABEL_DROPOUT = 0.1

# Set 0 to disable image previews and fixed-batch validation, including endpoints.
# A positive interval enables both diagnostics on the same epochs.
PREVIEW_EVERY_EPOCHS = 0
PREVIEW_SAMPLES_PER_CLASS = 2
PREVIEW_STEPS = 20
PREVIEW_GUIDANCE = 3.0
PREVIEW_SEED = 123

# One fixed validation batch, enabled by the shared preview interval above.
VALIDATION_BATCH_SIZE = 16
VALIDATION_SEED = 456


def _training_config(model, diffusion_config):
    """Record the recipe and label mapping required for epoch-boundary recovery."""
    return {
        "task": "class_conditional_ddpm",
        "model_config": model.config(),
        "data_root": str(DATA_DIR),
        "image_size": IMAGE_SIZE,
        "batch_size": BATCH_SIZE,
        "num_workers": NUM_WORKERS,
        "horizontal_flip": HORIZONTAL_FLIP,
        "seed": SEED,
        "learning_rate": LEARNING_RATE,
        "lr_decay_epoch": LR_DECAY_EPOCH,
        "lr_decay_factor": LR_DECAY_FACTOR,
        "lr_schedule": "constant" if LR_DECAY_FACTOR == 1.0 else "step",
        "weight_decay": WEIGHT_DECAY,
        "ema_decay": EMA_DECAY,
        "label_dropout": LABEL_DROPOUT,
        "class_names": list(CLASSES),
        "diffusion": diffusion_config,
        "preview_every_epochs": PREVIEW_EVERY_EPOCHS,
        "preview_samples_per_class": PREVIEW_SAMPLES_PER_CLASS,
        "preview_steps": PREVIEW_STEPS,
        "preview_guidance": PREVIEW_GUIDANCE,
        "preview_seed": PREVIEW_SEED,
        "validation_batch_size": VALIDATION_BATCH_SIZE,
        "validation_seed": VALIDATION_SEED,
    }


def _fixed_validation_batch(num_steps):
    """Read one balanced, unaugmented batch without advancing the training RNG."""
    loader = make_loader(
        root=DATA_DIR,
        split="validation",
        image_size=IMAGE_SIZE,
        batch_size=VALIDATION_BATCH_SIZE,
        num_workers=0,
        augment=False,
        shuffle=False,
        limit=VALIDATION_BATCH_SIZE,
    )
    generator = torch.Generator().manual_seed(VALIDATION_SEED)
    # DataLoader also draws its iterator seed from this independent generator.
    loader.generator = generator
    images, labels = next(iter(loader))
    return {
        "images": images,
        "labels": labels,
        "time_steps": torch.randint(num_steps, (len(images),), generator=generator),
        "noise": torch.randn(images.shape, generator=generator),
    }


def _update_condition_metrics(metrics, per_image_mse, condition_labels):
    """Group errors by retained class; the null-label group is unconditional."""
    sums = (
        torch.zeros(NUM_CLASSES + 1, device=per_image_mse.device)
        .scatter_add_(0, condition_labels, per_image_mse.detach())
        .tolist()
    )
    counts = torch.bincount(condition_labels, minlength=NUM_CLASSES + 1).tolist()
    for name, total, count in zip(
        (*CLASSES, "unconditional"), sums, counts, strict=True
    ):
        metrics.add_totals(f"mse_{name}", total, count)
    metrics.add_totals("mse_conditional", sum(sums[:-1]), sum(counts[:-1]))
    metrics.add_totals("label_dropout_rate", counts[-1], len(per_image_mse))


def main():
    set_seed(SEED)
    training_dir = OUTPUT_DIR / "training"
    device = try_gpu()
    model = DiffusionUNet(image_size=IMAGE_SIZE, num_classes=NUM_CLASSES).to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    diffusion_config = {
        "num_steps": NUM_DIFFUSION_STEPS,
        "beta_start": BETA_START,
        "beta_end": BETA_END,
    }
    diffusion = GaussianDiffusion(**diffusion_config).to(device)
    loader = make_loader(
        root=DATA_DIR,
        num_workers=NUM_WORKERS,
        augment=HORIZONTAL_FLIP,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
    )
    # Each column starts from the same noise in every class row.
    preview_generator = torch.Generator(device=device).manual_seed(PREVIEW_SEED)
    preview_noise = torch.randn(
        PREVIEW_SAMPLES_PER_CLASS,
        3,
        IMAGE_SIZE,
        IMAGE_SIZE,
        device=device,
        generator=preview_generator,
    ).repeat(NUM_CLASSES, 1, 1, 1)
    preview_labels = torch.arange(NUM_CLASSES, device=device).repeat_interleave(
        PREVIEW_SAMPLES_PER_CLASS
    )
    metrics = TrainingMetrics(
        training_dir,
        {
            "Noise MSE": ["mse"],
            "Noise MSE by timestep": ["mse_early", "mse_middle", "mse_late"],
            "Noise MSE by conditioning": ["mse_conditional", "mse_unconditional"],
            "Conditional noise MSE by class": [f"mse_{name}" for name in CLASSES],
            "Actual label dropout": ["label_dropout_rate"],
            "Fixed-batch EMA conditional noise MSE": ["validation_mse"],
        },
    )
    session = TrainingSession(
        training_dir,
        total_epochs=EPOCHS,
        models={"model": model, "ema": ema},
        optimizers={"optimizer": optimizer},
        checkpoint_every_epochs=1,
        checkpoint_dir=OUTPUT_DIR,
        checkpoint_name="training.pth",
        metadata=_training_config(model, diffusion_config),
    )
    start_epoch, state = session.start(
        RESUME_FROM,
        initial_state={
            "history": metrics.history,
            "global_step": 0,
            "preview_noise": preview_noise.cpu(),
            "preview_labels": preview_labels.cpu(),
            "validation_batch": (
                _fixed_validation_batch(diffusion.num_steps)
                if PREVIEW_EVERY_EPOCHS > 0
                else None
            ),
        },
    )
    metrics.history = state["history"]
    preview_noise = state["preview_noise"].to(device)
    preview_labels = state["preview_labels"].to(device)
    validation = state["validation_batch"]
    validation_noisy = None
    if validation is not None:
        validation = {name: tensor.to(device) for name, tensor in validation.items()}
        validation_noisy = diffusion.q_sample(
            validation["images"], validation["time_steps"], validation["noise"]
        )
    save_noise_schedule(diffusion, training_dir / "noise_schedule.png")
    with tqdm(
        total=EPOCHS * len(loader),
        initial=state["global_step"],
        desc=f"Epoch {min(start_epoch, EPOCHS)}/{EPOCHS}",
        unit="batch",
        dynamic_ncols=True,
    ) as progress:
        for epoch in range(start_epoch, EPOCHS + 1):
            model.train()
            learning_rate = LEARNING_RATE * (
                LR_DECAY_FACTOR if epoch > LR_DECAY_EPOCH else 1.0
            )
            for group in optimizer.param_groups:
                group["lr"] = learning_rate
            progress.set_description(f"Epoch {epoch}/{EPOCHS}", refresh=False)
            metrics.reset()
            for images, labels in loader:
                images = images.to(device)
                labels = labels.to(device)
                # Dropping labels teaches the same network its unconditional branch.
                condition_labels = drop_class_labels(
                    labels, num_classes=NUM_CLASSES, probability=LABEL_DROPOUT
                )
                time_steps = torch.randint(
                    diffusion.num_steps, (len(images),), device=device
                )
                noise = torch.randn_like(images)
                noisy = diffusion.q_sample(images, time_steps, noise)
                prediction = model(noisy, time_steps, condition_labels)
                per_image_mse = (
                    F.mse_loss(prediction, noise, reduction="none").flatten(1).mean(1)
                )
                loss = per_image_mse.mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                update_ema(ema, model, EMA_DECAY)
                metrics.update(len(images), mse=loss)
                update_time_bins(
                    metrics,
                    per_image_mse,
                    time_steps / diffusion.num_steps,
                    "mse",
                )
                _update_condition_metrics(metrics, per_image_mse, condition_labels)
                progress.set_postfix(
                    metrics.postfix("mse"), refresh=False
                )
                state["global_step"] += 1
                progress.update(1)
            save_model(
                OUTPUT_DIR / "ema.pth",
                ema,
                "unet",
                task="ddpm",
                diffusion=diffusion_config,
                label_dropout=LABEL_DROPOUT,
                data_root=DATA_DIR,
                augment=HORIZONTAL_FLIP,
            )
            if PREVIEW_EVERY_EPOCHS > 0 and (
                epoch == 1 or epoch % PREVIEW_EVERY_EPOCHS == 0 or epoch == EPOCHS
            ):
                # One EMA forward on fixed true labels, with no CFG or backprop.
                with torch.no_grad():
                    validation_prediction = ema(
                        validation_noisy, validation["time_steps"], validation["labels"]
                    )
                    validation_loss = F.mse_loss(
                        validation_prediction, validation["noise"]
                    )
                metrics.update(len(validation_noisy), validation_mse=validation_loss)
                generated = diffusion.sample(
                    ema,
                    preview_noise,
                    labels=preview_labels,
                    method="ddim",
                    steps=PREVIEW_STEPS,
                    eta=0.0,
                    guidance=PREVIEW_GUIDANCE,
                )
                save_image_row_grid(
                    generated.split(PREVIEW_SAMPLES_PER_CLASS),
                    CLASSES,
                    training_dir / f"epoch_{epoch:04d}.png",
                    title=f"EMA conditional DDPM - epoch {epoch}",
                    column_labels=[
                        f"Noise {index + 1}"
                        for index in range(PREVIEW_SAMPLES_PER_CLASS)
                    ],
                    dpi=120,
                )
            metrics.save(epoch)
            session.checkpoint(epoch, state)


if __name__ == "__main__":
    main()
