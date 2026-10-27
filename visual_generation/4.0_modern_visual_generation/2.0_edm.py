"""Train a class-conditional EDM denoiser with preconditioning and weighted MSE.

Training set: AFHQv2, 12,904 images (128x128 RGB; 3 classes).
Model size (default): 31.109 M total parameters.
"""

import copy

import torch
from tqdm import tqdm

from dl_utils.diffusion.checkpoints import save_model
from dl_utils.diffusion.data import NUM_CLASSES, make_loader
from dl_utils.diffusion.edm import EDMPreconditioner
from dl_utils.diffusion.unet import DiffusionUNet
from dl_utils.filesystem.directories import reset_dir
from dl_utils.filesystem.project_root import infer_project_root
from dl_utils.runtime.devices import try_gpu
from dl_utils.training.artifacts import TrainingMetrics
from dl_utils.training.ema import update_ema

# Paths and data
DATA_DIR = infer_project_root() / "data/afhqv2-128"
OUTPUT_DIR = infer_project_root() / "output/diffusion/edm"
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
LOG_SIGMA_MEAN = -1.2
LOG_SIGMA_STD = 1.2
SIGMA_DATA = 0.5


def main():
    torch.manual_seed(SEED)
    training_dir = OUTPUT_DIR / "training"
    reset_dir(training_dir)
    device = try_gpu()
    model = EDMPreconditioner(
        DiffusionUNet(num_classes=NUM_CLASSES), sigma_data=SIGMA_DATA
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
        {"Weighted denoising objective": ["loss"], "Unweighted denoising MSE": ["mse"]},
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
                sigma = (
                    LOG_SIGMA_MEAN
                    + LOG_SIGMA_STD * torch.randn(len(images), device=device)
                ).exp()
                noisy = images + sigma[:, None, None, None] * torch.randn_like(images)
                denoised = model(noisy, sigma, labels)
                weight = (sigma.square() + model.sigma_data**2) / (
                    sigma * model.sigma_data
                ).square()
                loss = (weight * (denoised - images).square().flatten(1).mean(1)).mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                update_ema(ema, model, EMA_DECAY)
                metrics.update(
                    len(images), loss=loss, mse=(denoised - images).square().mean()
                )
                progress.set_postfix(metrics.postfix("loss", "mse"), refresh=False)
                progress.update(1)
            save_model(
                OUTPUT_DIR / "latest.pth",
                ema,
                "edm",
                data_root=DATA_DIR,
                augment=HORIZONTAL_FLIP,
            )
            metrics.save(epoch)


if __name__ == "__main__":
    main()
