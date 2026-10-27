"""Train CDM with spatial observations, condition noise and class labels.

Training set: AFHQv2, 12,904 images (128x128 RGB; 3 classes).
Model size (default): 33.653 M total parameters.
"""

import copy

import torch
import torch.nn.functional as F
from tqdm import tqdm

from dl_utils.diffusion.checkpoints import save_model
from dl_utils.diffusion.data import low_resolution, make_loader
from dl_utils.diffusion.ddpm import GaussianDiffusion
from dl_utils.diffusion.reporting import update_time_bins
from dl_utils.diffusion.sr3 import SR3, augment_condition
from dl_utils.filesystem.directories import reset_dir
from dl_utils.filesystem.project_root import infer_project_root
from dl_utils.runtime.devices import try_gpu
from dl_utils.training.artifacts import TrainingMetrics
from dl_utils.training.ema import update_ema

# Paths and data
DATA_DIR = infer_project_root() / "data/afhqv2-128"
OUTPUT_DIR = infer_project_root() / "output/diffusion/sr3_cdm"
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
NUM_DIFFUSION_STEPS = 1000
BETA_START = 1e-4
BETA_END = 0.02
MAX_CONDITION_NOISE = 0.3


def main():
    torch.manual_seed(SEED)
    training_dir = OUTPUT_DIR / "training"
    reset_dir(training_dir)
    device = try_gpu()
    model = SR3(augmentation=True, class_conditional=True).to(device)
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
    metrics = TrainingMetrics(
        training_dir,
        {
            "Noise prediction": ["l1", "mse"],
            "Noise L1 by timestep": ["l1_early", "l1_middle", "l1_late"],
        },
    )
    with tqdm(
        total=EPOCHS * len(loader),
        desc=f"Epoch 1/{EPOCHS}",
        unit="batch",
        dynamic_ncols=True,
    ) as progress:
        for epoch in range(1, EPOCHS + 1):
            model.train()
            progress.set_description(f"Epoch {epoch}/{EPOCHS}", refresh=False)
            metrics.reset()
            for images, labels in loader:
                images, labels = images.to(device), labels.to(device)
                low = low_resolution(images)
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
                level = MAX_CONDITION_NOISE * torch.rand_like(power)
                observation = augment_condition(low, level)
                prediction = model(noisy, power, observation, labels, level)
                loss = F.l1_loss(prediction, noise)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                update_ema(ema, model, EMA_DECAY)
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
                diffusion_steps=diffusion.num_steps,
                diffusion={
                    "num_steps": diffusion.num_steps,
                    "beta_start": BETA_START,
                    "beta_end": BETA_END,
                },
                data_root=DATA_DIR,
                augment=HORIZONTAL_FLIP,
            )
            metrics.save(epoch)


if __name__ == "__main__":
    main()
