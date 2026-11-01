"""Add frozen DINOv2 representation alignment to SiT velocity training.

Training set: AFHQv2, 12,904 images (128x128 RGB; 3 classes).
Model size (default codec): 32.525 M total parameters (SiT only).
Auxiliary alignment projector: 0.296 M parameters.

First train 1.0_kl_autoencoder.py, then select its weights in CODEC_CHECKPOINT.
Training freezes that snapshot as codec.pth beside the generator checkpoint.
The frozen DINOv2 teacher also requires pretrained weights during training.
"""

import copy

import torch
import torch.nn.functional as F
from tqdm import tqdm

from dl_utils.diffusion import checkpoints as checkpoint_io
from dl_utils.diffusion.checkpoints import load_codec, save_model, snapshot_checkpoint
from dl_utils.diffusion.data import NUM_CLASSES, make_loader
from dl_utils.diffusion.ddpm import drop_class_labels
from dl_utils.diffusion.flow_matching import sample_flow_times
from dl_utils.diffusion.reporting import update_time_bins
from dl_utils.diffusion.training import TrainingRun
from dl_utils.diffusion.transformer import (
    DiffusionTransformer,
    RepresentationAlignment,
    TransformerBackboneConfig,
)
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
RESUME_FROM = None
MODEL_CONFIG: TransformerBackboneConfig = {
    "dim": 384,
    "depth": 12,
    "heads": 6,
    "patch_size": 2,
}

# Algorithm configuration
LABEL_DROPOUT = 0.1
TIME_DISTRIBUTION = "uniform"
TIME_MEAN = 0.0
TIME_STD = 1.0
TIME_SHIFT = 1.0
TIME_EMBEDDING_SCALE = 1000.0
REPA_LAYER = 5  # Alignment target layer, not backbone depth.
REPA_WEIGHT = 0.5


def main():
    torch.manual_seed(SEED)
    device = try_gpu()
    codec, scale = load_codec(CODEC_CHECKPOINT, device)
    model = DiffusionTransformer(
        image_size=codec.latent_size,
        in_channels=codec.latent_channels,
        out_channels=codec.latent_channels,
        **MODEL_CONFIG,
    ).to(device)
    if not 0 <= REPA_LAYER < len(model.blocks):
        raise ValueError("REPA_LAYER must select an existing Transformer block.")
    if REPA_WEIGHT < 0:
        raise ValueError("REPA_WEIGHT must be nonnegative.")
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
    recipe = {
        "task": "sit_repa",
        "model_config": model.config(),
        "path": "linear_data_to_noise",
        "prediction": "velocity_noise_minus_data",
        "time_sampling": {
            "distribution": TIME_DISTRIBUTION,
            "mean": TIME_MEAN,
            "std": TIME_STD,
            "shift": TIME_SHIFT,
            "importance_weighting": False,
        },
        "time_embedding_scale": TIME_EMBEDDING_SCALE,
        "label_dropout": LABEL_DROPOUT,
        "alignment": {
            "teacher": "facebookresearch/dinov2:main/dinov2_vits14",
            "preprocessing": "ImageNet_normalization_bicubic_224",
            "grid_matching": "bilinear_patch_grid",
            "layer": REPA_LAYER,
            "weight": REPA_WEIGHT,
        },
        "codec": codec.checkpoint_reference,
        "data": checkpoint_io.data_config(root=DATA_DIR, augment=HORIZONTAL_FLIP),
        "latent_scale": scale,
        "seed": SEED,
        "batch_size": BATCH_SIZE,
        "num_workers": NUM_WORKERS,
        "augment": HORIZONTAL_FLIP,
        "optimizer": {
            "name": "AdamW",
            "lr": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
        },
        "ema_decay": EMA_DECAY,
    }
    snapshot_checkpoint(
        CODEC_CHECKPOINT, OUTPUT_DIR / "codec.pth", expected=codec.checkpoint_reference
    )
    run = TrainingRun(
        OUTPUT_DIR,
        models={
            "model": model,
            "ema": ema,
            "alignment_projector": alignment.projector,
            "alignment_teacher": alignment.teacher,
        },
        optimizers={"optimizer": optimizer},
        recipe=recipe,
        resume_from=RESUME_FROM,
    )
    metrics = TrainingMetrics(
        run.training_dir,
        {
            "Total objective": ["loss"],
            "Velocity MSE": ["velocity_mse"],
            "Representation alignment": ["alignment"],
            "Velocity MSE by time": ["mse_early", "mse_middle", "mse_late"],
        },
    )
    run.restore_metrics(metrics)
    step = run.state.get("step", 0)
    with tqdm(
        total=(EPOCHS - run.start_epoch) * len(loader),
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
                with torch.no_grad():
                    clean = codec.encode_latent(images, latent_scale=scale)
                labels = drop_class_labels(
                    labels, num_classes=NUM_CLASSES, probability=LABEL_DROPOUT
                )
                time = sample_flow_times(
                    len(clean),
                    device=device,
                    distribution=TIME_DISTRIBUTION,
                    mean=TIME_MEAN,
                    std=TIME_STD,
                    shift=TIME_SHIFT,
                )
                noise = torch.randn_like(clean)
                t = time[:, None, None, None]
                state = (1 - t) * clean + t * noise
                velocity, tokens = model(
                    state, time * TIME_EMBEDDING_SCALE, labels, return_layer=REPA_LAYER
                )
                velocity_loss = F.mse_loss(velocity, noise - clean)
                alignment_loss = alignment(tokens, images).mean()
                loss = velocity_loss + REPA_WEIGHT * alignment_loss
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                step += 1
                update_ema(ema, model, EMA_DECAY)
                metrics.update(
                    len(images),
                    loss=loss,
                    velocity_mse=velocity_loss,
                    alignment=alignment_loss,
                )
                update_time_bins(
                    metrics,
                    (velocity - (noise - clean)).square().flatten(1).mean(1),
                    time,
                    "mse",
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
                codec_reference=codec.checkpoint_reference,
                algorithm=recipe,
            )
            metrics.save(epoch)
            run.save(epoch, metrics=metrics, step=step)


if __name__ == "__main__":
    main()
