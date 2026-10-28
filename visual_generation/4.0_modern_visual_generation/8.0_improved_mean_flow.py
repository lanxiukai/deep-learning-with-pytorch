"""Train iMF mean velocity and its auxiliary instantaneous-velocity head in FP32.

Training set: AFHQv2, 12,904 images (128x128 RGB; 3 classes).
Model size (default codec): 21.621 M total parameters (both velocity heads).

First train 1.0_kl_autoencoder.py, then set CODEC_CHECKPOINT to a named copy
of its trained weights. Keep that exact codec for the generator's evaluation.
"""

import copy

import torch
from tqdm import tqdm

from dl_utils.diffusion.checkpoints import load_codec, save_model
from dl_utils.diffusion.data import make_loader
from dl_utils.diffusion.flow_matching import ImprovedMeanFlow, imf_loss
from dl_utils.filesystem.directories import reset_dir
from dl_utils.filesystem.project_root import infer_project_root
from dl_utils.runtime.devices import try_gpu
from dl_utils.training.artifacts import TrainingMetrics
from dl_utils.training.ema import update_ema

# Paths and data
DATA_DIR = infer_project_root() / "data/afhqv2-128"
OUTPUT_DIR = infer_project_root() / "output/diffusion/imf"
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
EQUAL_TIME_PROBABILITY = 0.5
FULL_INTERVAL_PROBABILITY = 0.5
MAX_GUIDANCE = 5.0
GUIDANCE_LOWER_MAX = 0.3
GUIDANCE_UPPER_MIN = 0.7
ADAPTIVE_EPSILON = 1e-3
AUXILIARY_WEIGHT = 1.0


def main():
    torch.manual_seed(SEED)
    training_dir = OUTPUT_DIR / "training"
    reset_dir(training_dir)
    device = try_gpu()
    codec, scale = load_codec(CODEC_CHECKPOINT, device)
    model = ImprovedMeanFlow(
        image_size=codec.latent_size,
        in_channels=codec.latent_channels,
        out_channels=codec.latent_channels,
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
            "Adaptively weighted objective": ["loss"],
            "Unweighted velocity errors": ["main_mse", "auxiliary_mse"],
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
                # imf_loss shares CFG label dropout and uses its mask in the target.
                per_image, main_error, auxiliary_error = imf_loss(
                    model,
                    clean,
                    labels,
                    label_dropout=LABEL_DROPOUT,
                    equal_time_probability=EQUAL_TIME_PROBABILITY,
                    full_interval_probability=FULL_INTERVAL_PROBABILITY,
                    max_guidance=MAX_GUIDANCE,
                    guidance_lower_max=GUIDANCE_LOWER_MAX,
                    guidance_upper_min=GUIDANCE_UPPER_MIN,
                    adaptive_epsilon=ADAPTIVE_EPSILON,
                    auxiliary_weight=AUXILIARY_WEIGHT,
                    return_components=True,
                )
                loss = per_image.mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                update_ema(ema, model, EMA_DECAY)
                metrics.update(
                    len(images),
                    loss=loss,
                    main_mse=main_error.mean(),
                    auxiliary_mse=auxiliary_error.mean(),
                )
                progress.set_postfix(metrics.postfix("loss", "main_mse"), refresh=False)
                progress.update(1)
            save_model(
                OUTPUT_DIR / "latest.pth",
                ema,
                "imf",
                latent_scale=scale,
                data_root=DATA_DIR,
                augment=HORIZONTAL_FLIP,
            )
            metrics.save(epoch)


if __name__ == "__main__":
    main()
