"""Train SR3 continuous-power denoising with low-resolution observations.

Training set: AFHQv2, 12,904 images (128x128 RGB; 3 classes).
Model size (default): 33.569 M total parameters.
"""

import copy

import torch
import torch.nn.functional as F
from tqdm import tqdm

from dl_utils.diffusion import checkpoints as checkpoint_io
from dl_utils.diffusion.checkpoints import save_model
from dl_utils.diffusion.data import low_resolution, make_loader
from dl_utils.diffusion.ddpm import GaussianDiffusion
from dl_utils.diffusion.reporting import update_time_bins
from dl_utils.diffusion.sr3 import SR3, spatial_condition
from dl_utils.diffusion.training import TrainingRun
from dl_utils.filesystem.project_root import infer_project_root
from dl_utils.runtime.devices import try_gpu
from dl_utils.training.artifacts import TrainingMetrics
from dl_utils.training.ema import update_ema

# Paths and data
DATA_DIR = infer_project_root() / "data/afhqv2-128"
OUTPUT_DIR = infer_project_root() / "output/diffusion/sr3"
BATCH_SIZE = 16
NUM_WORKERS = 4
HORIZONTAL_FLIP = True
SEED = 42

# Training configuration
EPOCHS = 100
LEARNING_RATE = 2e-4
WEIGHT_DECAY = 0.0
EMA_DECAY = 0.999
RESUME_FROM = None

# Algorithm configuration
NUM_DIFFUSION_STEPS = 1000
BETA_START = 1e-4
BETA_END = 0.02


# Train aligned, shuffled and removed observations in separate OUTPUT_DIR values.
CONDITION_MODE = "aligned"


def main():
    torch.manual_seed(SEED)
    device = try_gpu()
    model = SR3().to(device)
    diffusion = GaussianDiffusion(
        num_steps=NUM_DIFFUSION_STEPS, beta_start=BETA_START, beta_end=BETA_END
    ).to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    loader = make_loader(
        root=DATA_DIR,
        num_workers=NUM_WORKERS,
        augment=HORIZONTAL_FLIP,
        batch_size=BATCH_SIZE,
    )
    recipe = {
        "data": checkpoint_io.data_config(root=DATA_DIR, augment=HORIZONTAL_FLIP),
        "num_workers": NUM_WORKERS,
        "task": "sr3",
        "seed": SEED,
        "batch_size": BATCH_SIZE,
        "model": model.config(),
        "horizontal_flip": HORIZONTAL_FLIP,
        "optimizer": {
            "name": "AdamW",
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
        },
        "ema_decay": EMA_DECAY,
        "condition_mode": CONDITION_MODE,
        "observation": {
            "scale_factor": 0.5,
            "mode": "bicubic",
            "align_corners": False,
            "antialias": True,
            "range": [-1, 1],
            "upsampling": "antialiased bicubic",
        },
        "objective": "epsilon_l1",
        "time_condition": "continuous cumulative power * 1000",
        "continuous_sampling": "uniform index then uniform cumulative power in adjacent interval",
        "sampler_variance": "merged-grid beta; final transition variance zero",
        "diffusion": {
            "num_steps": diffusion.num_steps,
            "beta_start": BETA_START,
            "beta_end": BETA_END,
        },
        "conditional": False,
        "condition_augmentation": {"enabled": False},
    }
    run = TrainingRun(
        OUTPUT_DIR,
        models={"model": model, "ema": ema},
        optimizers={"optimizer": optimizer},
        recipe=recipe,
        resume_from=RESUME_FROM,
    )
    step = run.state.get("step", 0)
    metrics = TrainingMetrics(
        run.training_dir,
        {
            "Noise prediction": ["l1", "mse"],
            "Noise L1 by timestep": ["l1_early", "l1_middle", "l1_late"],
        },
    )
    run.restore_metrics(metrics)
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
            for images, labels in loader:
                images, labels = images.to(device), labels.to(device)
                low = spatial_condition(low_resolution(images), CONDITION_MODE)
                index = torch.randint(
                    diffusion.num_steps, (len(images),), device=device
                )
                low_power = diffusion.alpha_bars[index]
                high_power = diffusion.alpha_bars_with_clean[index]
                # Sample cumulative power inside an interval, not sqrt(power).
                power = low_power + torch.rand_like(low_power) * (
                    high_power - low_power
                )
                noise = torch.randn_like(images)
                noisy = (
                    power.sqrt()[:, None, None, None] * images
                    + (1 - power).sqrt()[:, None, None, None] * noise
                )
                prediction = model(noisy, power, low)
                loss = F.l1_loss(prediction, noise)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                update_ema(ema, model, EMA_DECAY)
                step += 1
                metrics.update(
                    len(images), l1=loss, mse=(prediction - noise).square().mean()
                )
                update_time_bins(
                    metrics,
                    (prediction - noise).abs().flatten(1).mean(1),
                    index / diffusion.num_steps,
                    "l1",
                )
                progress.set_postfix(metrics.postfix("l1", "mse"), refresh=False)
                progress.update(1)
            save_model(
                OUTPUT_DIR / "latest.pth",
                ema,
                "sr3",
                algorithm=recipe,
                diffusion={
                    "num_steps": diffusion.num_steps,
                    "beta_start": BETA_START,
                    "beta_end": BETA_END,
                },
                data_root=DATA_DIR,
                augment=HORIZONTAL_FLIP,
            )
            metrics.save(epoch)
            run.save(epoch, metrics=metrics, step=step)


if __name__ == "__main__":
    main()
