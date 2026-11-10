"""Learn the VP marginal score with sigma-weighted denoising score matching.

Training set: AFHQv2, 12,904 images (128x128 RGB; 3 classes).
Model size (default): 31.108 M total parameters.
Only the final U-Net output normalization uses one group.

Each epoch saves ema.pth, training.pth and training/metrics.{csv,png}.
Before training, training/noise_schedule.png shows the continuous VP coefficients.
EMA Heun previews are disabled by default. A positive PREVIEW_EVERY_EPOCHS enables
fixed-noise previews at the first/last epoch and that interval, with final denoising.
RESUME_FROM restores the model, EMA, optimizer, metrics and random states, then
resumes from the next epoch.
"""

import copy

import torch
import torch.nn.functional as F
from torchvision.utils import save_image
from tqdm import tqdm

from dl_utils.diffusion.checkpoints import save_model
from dl_utils.diffusion.data import make_loader
from dl_utils.diffusion.reporting import save_vp_noise_schedule, update_time_bins
from dl_utils.diffusion.unet import TimeConditionedUNet
from dl_utils.diffusion.vp_sde import VPSDE
from dl_utils.filesystem.project_root import infer_project_root
from dl_utils.runtime.devices import try_gpu
from dl_utils.runtime.randomness import set_seed
from dl_utils.training.artifacts import TrainingMetrics
from dl_utils.training.ema import update_ema
from dl_utils.training.session import TrainingSession

PROJECT_ROOT = infer_project_root()
DATA_DIR = PROJECT_ROOT / "data/afhqv2-128"
OUTPUT_DIR = PROJECT_ROOT / "output/diffusion/vp-sde"

# Data configuration
IMAGE_SIZE = 128
BATCH_SIZE = 16
NUM_WORKERS = 4
HORIZONTAL_FLIP = True
SEED = 42

# Model configuration
OUTPUT_NORM_GROUPS = 1

# Training configuration
EPOCHS = 140
LEARNING_RATE = 2e-4
# Keep 2e-4 through epoch 150; the selected default stops at epoch 140.
LR_DECAY_EPOCH = 150
LR_DECAY_FACTOR = 0.25
WEIGHT_DECAY = 0.0
EMA_DECAY = 0.999
# Optional: resume from OUTPUT_DIR / "training.pth".
# The selected epoch-140 snapshot requires EPOCHS >= 150 for its saved budget.
RESUME_FROM = None

# Algorithm configuration
BETA_MIN = 0.1
BETA_MAX = 14.5
TIME_MIN = 1e-3
# Scale continuous time for the U-Net embedding without changing the VP process.
TIME_EMBEDDING_SCALE = 900.0

# Set 0 to disable image previews, including the first and last epochs.
PREVIEW_EVERY_EPOCHS = 0
NUM_PREVIEW = 4
PREVIEW_STEPS = 20
PREVIEW_SEED = 123


def _training_config(model, sde_config):
    """Record the recipe required for epoch-boundary recovery; epochs may grow."""
    return {
        "task": "vp",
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
        "sde": sde_config,
        "time_min": TIME_MIN,
        "time_embedding_scale": TIME_EMBEDDING_SCALE,
        "preview_every_epochs": PREVIEW_EVERY_EPOCHS,
        "num_preview": NUM_PREVIEW,
        "preview_steps": PREVIEW_STEPS,
        "preview_seed": PREVIEW_SEED,
    }


def main():
    set_seed(SEED)
    training_dir = OUTPUT_DIR / "training"
    device = try_gpu()
    model = TimeConditionedUNet(
        image_size=IMAGE_SIZE, output_norm_groups=OUTPUT_NORM_GROUPS
    ).to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    sde_config = {"beta_min": BETA_MIN, "beta_max": BETA_MAX}
    sde = VPSDE(**sde_config)
    loader = make_loader(
        root=DATA_DIR,
        num_workers=NUM_WORKERS,
        augment=HORIZONTAL_FLIP,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
    )
    # An independent generator keeps preview setup off the training RNG.
    preview_generator = torch.Generator(device=device).manual_seed(PREVIEW_SEED)
    fixed_noise = torch.randn(
        NUM_PREVIEW,
        model.in_channels,
        IMAGE_SIZE,
        IMAGE_SIZE,
        device=device,
        generator=preview_generator,
    )
    metrics = TrainingMetrics(
        training_dir,
        {
            "Sigma-weighted score MSE": ["mse"],
            "Sigma-weighted score MSE by time": ["mse_early", "mse_middle", "mse_late"],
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
        metadata=_training_config(model, sde_config),
    )
    start_epoch, state = session.start(
        RESUME_FROM,
        initial_state={
            "history": metrics.history,
            "fixed_noise": fixed_noise.cpu(),
            "global_step": 0,
        },
    )
    metrics.history = state["history"]
    fixed_noise = state["fixed_noise"].to(device)
    save_vp_noise_schedule(sde, training_dir / "noise_schedule.png", time_min=TIME_MIN)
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
            for images, _ in loader:
                images = images.to(device)
                # t=0 has zero noise variance, so use interior times for score matching.
                time = TIME_MIN + (1 - TIME_MIN) * torch.rand(
                    len(images), device=device
                )
                noise = torch.randn_like(images)
                noisy, _, sigma = sde.q_sample(images, time, noise)
                score = model(noisy, time * TIME_EMBEDDING_SCALE)
                per_image_mse = (
                    F.mse_loss(sigma * score, -noise, reduction="none")
                    .flatten(1)
                    .mean(1)
                )
                loss = per_image_mse.mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                update_ema(ema, model, EMA_DECAY)
                metrics.update(len(images), mse=loss)
                update_time_bins(metrics, per_image_mse, time, "mse")
                progress.set_postfix(metrics.postfix("mse"), refresh=False)
                state["global_step"] += 1
                progress.update(1)
            save_model(
                OUTPUT_DIR / "ema.pth",
                ema,
                "unet",
                task="vp",
                sde=sde_config,
                time_min=TIME_MIN,
                time_embedding_scale=TIME_EMBEDDING_SCALE,
                data_root=DATA_DIR,
                augment=HORIZONTAL_FLIP,
            )
            # Deterministic EMA Heun previews do not consume the training RNG.
            if PREVIEW_EVERY_EPOCHS > 0 and (
                epoch == 1 or epoch % PREVIEW_EVERY_EPOCHS == 0 or epoch == EPOCHS
            ):
                generated = sde.sample(
                    ema,
                    fixed_noise,
                    steps=PREVIEW_STEPS,
                    solver="heun",
                    time_min=TIME_MIN,
                    time_embedding_scale=TIME_EMBEDDING_SCALE,
                )
                save_image(
                    generated,
                    training_dir / f"epoch_{epoch:04d}.png",
                    nrow=NUM_PREVIEW,
                    normalize=True,
                    value_range=(-1, 1),
                )
            metrics.save(epoch)
            session.checkpoint(epoch, state)


if __name__ == "__main__":
    main()
