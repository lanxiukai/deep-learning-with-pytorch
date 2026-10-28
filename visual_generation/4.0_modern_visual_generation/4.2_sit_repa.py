"""Add frozen DINOv2 representation alignment to SiT velocity training.

Training set: AFHQv2, 12,904 images (128x128 RGB; 3 classes).
Model size (default codec): 32.525 M total parameters (SiT only).
Auxiliary alignment projector: 0.296 M parameters.

First train 1.0_kl_autoencoder.py, then set CODEC_CHECKPOINT to a named copy
of its trained weights. Keep that exact codec for the generator's evaluation.
The frozen DINOv2 teacher also requires pretrained weights during training.
"""

import copy

import torch
import torch.nn.functional as F
from tqdm import tqdm

from dl_utils.diffusion.checkpoints import load_codec, save_model
from dl_utils.diffusion.data import NUM_CLASSES, make_loader
from dl_utils.diffusion.ddpm import drop_class_labels
from dl_utils.diffusion.transformer import DiffusionTransformer, RepresentationAlignment
from dl_utils.filesystem.directories import reset_dir
from dl_utils.filesystem.project_root import infer_project_root
from dl_utils.runtime.devices import try_gpu
from dl_utils.training.artifacts import TrainingMetrics
from dl_utils.training.ema import update_ema

# Paths and data
DATA_DIR = infer_project_root() / "data/afhqv2-128"
OUTPUT_DIR = infer_project_root() / "output/diffusion/sit_repa"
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
REPA_LAYER = 5  # Alignment target layer, not backbone depth.
REPA_WEIGHT = 0.5


def main():
    torch.manual_seed(SEED)
    training_dir = OUTPUT_DIR / "training"
    reset_dir(training_dir)
    device = try_gpu()
    codec, scale = load_codec(CODEC_CHECKPOINT, device)
    model = DiffusionTransformer(
        image_size=codec.latent_size,
        in_channels=codec.latent_channels,
        out_channels=codec.latent_channels,
    ).to(device)
    alignment = RepresentationAlignment(model.dim).to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(
        list(model.parameters()) + list(alignment.projector.parameters()),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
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
            "Velocity MSE": ["velocity_mse"],
            "Representation alignment": ["alignment"],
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
                time = torch.rand(len(clean), device=device)
                noise = torch.randn_like(clean)
                t = time[:, None, None, None]
                state = (1 - t) * clean + t * noise
                velocity, tokens = model(
                    state, time * 1000, labels, return_layer=REPA_LAYER
                )
                velocity_loss = F.mse_loss(velocity, noise - clean)
                alignment_loss = alignment(tokens, images).mean()
                loss = velocity_loss + REPA_WEIGHT * alignment_loss
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                update_ema(ema, model, EMA_DECAY)
                metrics.update(
                    len(images),
                    loss=loss,
                    velocity_mse=velocity_loss,
                    alignment=alignment_loss,
                )
                progress.set_postfix(
                    metrics.postfix("loss", "alignment"), refresh=False
                )
                progress.update(1)
            save_model(
                OUTPUT_DIR / "latest.pth",
                ema,
                "dit",
                latent_scale=scale,
                data_root=DATA_DIR,
                augment=HORIZONTAL_FLIP,
            )
            metrics.save(epoch)


if __name__ == "__main__":
    main()
