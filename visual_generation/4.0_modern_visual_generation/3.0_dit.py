"""Train DiT epsilon prediction and learned-range variance in the frozen latent space.

Training set: AFHQv2, 12,904 images (128x128 RGB; 3 classes).
Model size (default codec): 32.531 M total parameters (DiT only).

First train 1.0_kl_autoencoder.py, then set CODEC_CHECKPOINT to a named copy
of its trained weights. Keep that exact codec for the generator's evaluation.
"""

import copy

import torch
from tqdm import tqdm

from dl_utils.diffusion.checkpoints import load_codec, save_model
from dl_utils.diffusion.data import NUM_CLASSES, make_loader
from dl_utils.diffusion.ddpm import LearnedVarianceDiffusion, drop_class_labels
from dl_utils.diffusion.transformer import DiffusionTransformer
from dl_utils.filesystem.directories import reset_dir
from dl_utils.filesystem.project_root import infer_project_root
from dl_utils.runtime.devices import try_gpu
from dl_utils.training.artifacts import TrainingMetrics
from dl_utils.training.ema import update_ema

# Paths and data
DATA_DIR = infer_project_root() / "data/afhqv2-128"
OUTPUT_DIR = infer_project_root() / "output/diffusion/dit"
CODEC_CHECKPOINT = infer_project_root() / "output/diffusion/kl_autoencoder/latest.pth"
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
VARIANCE_WEIGHT = 0.001


def main():
    torch.manual_seed(SEED)
    training_dir = OUTPUT_DIR / "training"
    reset_dir(training_dir)
    device = try_gpu()
    codec, scale = load_codec(CODEC_CHECKPOINT, device)
    model = DiffusionTransformer(
        image_size=codec.latent_size,
        in_channels=codec.latent_channels,
        out_channels=2 * codec.latent_channels,
    ).to(device)
    diffusion = LearnedVarianceDiffusion(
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
            "Total objective": ["loss"],
            "Noise MSE": ["mse"],
            "Unweighted variational term": ["vb"],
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
                with torch.no_grad():
                    clean = codec.encode_latent(images, latent_scale=scale)
                labels = drop_class_labels(
                    labels, num_classes=NUM_CLASSES, probability=LABEL_DROPOUT
                )
                time = torch.randint(diffusion.num_steps, (len(clean),), device=device)
                losses = diffusion.training_losses(
                    model,
                    clean,
                    time,
                    torch.randn_like(clean),
                    labels,
                    variance_weight=VARIANCE_WEIGHT,
                )
                loss = losses.total.mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                update_ema(ema, model, EMA_DECAY)
                metrics.update(
                    len(images),
                    loss=loss,
                    mse=losses.epsilon_mse.mean(),
                    vb=losses.variational_loss.mean(),
                )
                progress.set_postfix(metrics.postfix("loss", "mse"), refresh=False)
                progress.update(1)
            save_model(
                OUTPUT_DIR / "latest.pth",
                ema,
                "dit",
                latent_scale=scale,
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
