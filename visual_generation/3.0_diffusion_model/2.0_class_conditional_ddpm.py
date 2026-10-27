"""Learn a class-conditional DDPM and its null branch for classifier-free guidance.

Training set: AFHQv2, 12,904 images (128x128 RGB; 3 classes).
Model size (default): 31.109 M total parameters.
"""

import copy

import torch
import torch.nn.functional as F
from tqdm import tqdm

from dl_utils.diffusion.checkpoints import save_model
from dl_utils.diffusion.data import NUM_CLASSES, make_loader
from dl_utils.diffusion.ddpm import GaussianDiffusion
from dl_utils.diffusion.reporting import update_time_bins
from dl_utils.diffusion.unet import DiffusionUNet
from dl_utils.filesystem.directories import reset_dir
from dl_utils.filesystem.project_root import infer_project_root
from dl_utils.runtime.devices import try_gpu
from dl_utils.training.artifacts import TrainingMetrics
from dl_utils.training.ema import update_ema

# Paths and data
DATA_DIR = infer_project_root() / "data/afhqv2-128"
OUTPUT_DIR = infer_project_root() / "output/diffusion/class_conditional_ddpm"
IMAGE_SIZE = 128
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
LABEL_DROPOUT = 0.1
NUM_DIFFUSION_STEPS = 1000
BETA_START = 1e-4
BETA_END = 0.02


def main():
    torch.manual_seed(SEED)
    training_dir = OUTPUT_DIR / "training"
    reset_dir(training_dir)
    device = try_gpu()
    model = DiffusionUNet(image_size=IMAGE_SIZE, num_classes=NUM_CLASSES).to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    diffusion = GaussianDiffusion(
        num_steps=NUM_DIFFUSION_STEPS, beta_start=BETA_START, beta_end=BETA_END
    ).to(device)
    loader = make_loader(
        root=DATA_DIR,
        num_workers=NUM_WORKERS,
        augment=HORIZONTAL_FLIP,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
    )
    metrics = TrainingMetrics(
        training_dir,
        {
            "Noise MSE": ["mse"],
            "Noise MSE by timestep": ["mse_early", "mse_middle", "mse_late"],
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
                images = images.to(device)
                labels = labels.to(device)
                # Dropping labels teaches the same network its unconditional branch.
                labels = torch.where(
                    torch.rand(len(labels), device=device) < LABEL_DROPOUT,
                    NUM_CLASSES,
                    labels,
                )
                time = torch.randint(diffusion.num_steps, (len(images),), device=device)
                noise = torch.randn_like(images)
                noisy = diffusion.q_sample(images, time, noise)
                prediction = model(noisy, time, labels)
                loss = F.mse_loss(prediction, noise)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                update_ema(ema, model, EMA_DECAY)
                metrics.update(len(images), mse=loss)
                update_time_bins(
                    metrics,
                    (prediction - noise).square().flatten(1).mean(1),
                    time / diffusion.num_steps,
                    "mse",
                )
                progress.set_postfix(metrics.postfix("mse"), refresh=False)
                progress.update(1)
            save_model(
                OUTPUT_DIR / "latest.pth",
                ema,
                "unet",
                task="ddpm",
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
