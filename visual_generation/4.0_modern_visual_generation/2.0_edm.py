"""Train a class-conditional EDM denoiser with preconditioning and weighted MSE.

Training set: AFHQv2, 12,904 images (128x128 RGB; 3 classes).
Model size (default): 31.109 M total parameters.
"""

import copy

import torch
from tqdm import tqdm

from dl_utils.diffusion import checkpoints
from dl_utils.diffusion.checkpoints import save_model
from dl_utils.diffusion.data import NUM_CLASSES, make_loader
from dl_utils.diffusion.edm import EDMPreconditioner
from dl_utils.diffusion.training import TrainingRun
from dl_utils.diffusion.unet import TimeConditionedUNet
from dl_utils.filesystem.project_root import infer_project_root
from dl_utils.runtime.devices import try_gpu
from dl_utils.training.artifacts import TrainingMetrics
from dl_utils.training.ema import update_ema

# Paths and data
DATA_DIR = infer_project_root() / "data/afhqv2-128"
OUTPUT_DIR = infer_project_root() / "output/diffusion/edm"
RESUME_FROM = None  # Set to a training.pth file to resume an epoch boundary.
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
    device = try_gpu()
    model = EDMPreconditioner(
        TimeConditionedUNet(num_classes=NUM_CLASSES), sigma_data=SIGMA_DATA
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
        "task": "edm",
        "data": checkpoints.data_config(root=DATA_DIR, augment=HORIZONTAL_FLIP),
        "conditional": True,
        "model_config": model.config(),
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
        "noise_distribution": {
            "name": "log_normal",
            "mean": LOG_SIGMA_MEAN,
            "std": LOG_SIGMA_STD,
        },
        "sigma_data": SIGMA_DATA,
        "noise_embedding": "250 * log(sigma), before U-Net's division by 1000",
        "objective": "EDM weighted pixel MSE",
        "classifier_free_guidance": False,
    }
    run = TrainingRun(
        OUTPUT_DIR,
        models={"model": model, "ema": ema},
        optimizers={"optimizer": optimizer},
        recipe=recipe,
        resume_from=RESUME_FROM,
    )
    metrics = TrainingMetrics(
        run.training_dir,
        {"Weighted denoising objective": ["loss"], "Unweighted denoising MSE": ["mse"]},
    )
    run.restore_metrics(metrics)
    step = run.state.get("step", 0)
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
                step += 1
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
                algorithm=recipe,
            )
            metrics.save(epoch)
            run.save(epoch, metrics=metrics, step=step)


if __name__ == "__main__":
    main()
