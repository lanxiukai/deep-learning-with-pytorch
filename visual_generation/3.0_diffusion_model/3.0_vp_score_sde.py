"""Learn the VP marginal score with sigma-weighted denoising score matching.

Training set: AFHQv2, 12,904 images (128x128 RGB; 3 classes).
Model size (default): 31.108 M total parameters.
"""

import copy

import torch
import torch.nn.functional as F
from tqdm import tqdm

from dl_utils.diffusion.checkpoints import save_model
from dl_utils.diffusion.data import make_loader
from dl_utils.diffusion.reporting import update_time_bins
from dl_utils.diffusion.score_sde import VPSDE
from dl_utils.diffusion.unet import DiffusionUNet
from dl_utils.filesystem.directories import reset_dir
from dl_utils.filesystem.project_root import infer_project_root
from dl_utils.runtime.devices import try_gpu
from dl_utils.training.artifacts import TrainingMetrics
from dl_utils.training.ema import update_ema

# Paths and data
DATA_DIR = infer_project_root() / "data/afhqv2-128"
OUTPUT_DIR = infer_project_root() / "output/diffusion/vp"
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
BETA_MIN = 0.1
BETA_MAX = 20.0
TIME_MIN = 1e-3
# Scale continuous time for the U-Net embedding without changing the VP process.
TIME_EMBEDDING_SCALE = 1000.0


def main():
    torch.manual_seed(SEED)
    training_dir = OUTPUT_DIR / "training"
    reset_dir(training_dir)
    device = try_gpu()
    model = DiffusionUNet(image_size=IMAGE_SIZE).to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    sde = VPSDE(beta_min=BETA_MIN, beta_max=BETA_MAX)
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
            "Sigma-weighted score MSE": ["mse"],
            "Score MSE by time": ["mse_early", "mse_middle", "mse_late"],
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
                # t=0 has zero noise variance, so use interior times for score matching.
                time = TIME_MIN + (1 - TIME_MIN) * torch.rand(
                    len(images), device=device
                )
                noise = torch.randn_like(images)
                noisy, _, sigma = sde.marginal_sample(images, time, noise)
                score = model(noisy, time * TIME_EMBEDDING_SCALE)
                loss = F.mse_loss(sigma * score, -noise)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                update_ema(ema, model, EMA_DECAY)
                metrics.update(len(images), mse=loss)
                update_time_bins(
                    metrics,
                    (sigma * score + noise).square().flatten(1).mean(1),
                    time,
                    "mse",
                )
                progress.set_postfix(metrics.postfix("mse"), refresh=False)
                progress.update(1)
            save_model(
                OUTPUT_DIR / "latest.pth",
                ema,
                "unet",
                task="vp",
                sde={"beta_min": BETA_MIN, "beta_max": BETA_MAX},
                time_min=TIME_MIN,
                time_embedding_scale=TIME_EMBEDDING_SCALE,
                data_root=DATA_DIR,
                augment=HORIZONTAL_FLIP,
            )
            metrics.save(epoch)


if __name__ == "__main__":
    main()
