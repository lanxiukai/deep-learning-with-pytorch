"""Train DiT epsilon prediction and learned-range variance in the frozen latent space.

Training set: AFHQv2, 12,904 images (128x128 RGB; 3 classes).
Model size (default codec): 32.531 M total parameters (DiT only).
The frozen KL codec adds 3.617 M parameters and supplies scaled f=8 latents.
DiT predicts one noise value and one learned-range variance parameter per
latent coordinate.

First train 1.0_kl_autoencoder.py. Its exact checkpoint is frozen as codec.pth
beside this generator. For resume, select that snapshot if the original codec
checkpoint has changed. Use separate OUTPUT_DIR values for retrained variants.
Each epoch saves latest.pth, training.pth and training/metrics.{csv,png}.
"""

import copy

import torch
from tqdm import tqdm

from dl_utils.diffusion.checkpoints import load_codec, save_model
from dl_utils.diffusion.data import NUM_CLASSES, make_loader
from dl_utils.diffusion.guidance import drop_class_labels
from dl_utils.diffusion.posterior import LearnedVarianceDiffusion
from dl_utils.diffusion.training import TrainingRun, training_recipe
from dl_utils.diffusion.transformer import DiffusionTransformer
from dl_utils.filesystem.project_root import infer_project_root
from dl_utils.runtime.devices import try_gpu
from dl_utils.training.artifacts import TrainingMetrics
from dl_utils.training.ema import update_ema

# Paths and data
DATA_DIR = infer_project_root() / "data/afhqv2-128"
OUTPUT_DIR = infer_project_root() / "output/diffusion/dit"
CODEC_CHECKPOINT = infer_project_root() / "output/diffusion/kl_autoencoder/latest.pth"
BATCH_SIZE = 64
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
LABEL_DROPOUT = 0.1
NUM_DIFFUSION_STEPS = 1000
BETA_START = 1e-4
BETA_END = 0.02
VARIANCE_WEIGHT = 0.001


def main():
    torch.manual_seed(SEED)
    device = try_gpu()
    codec, scale = load_codec(
        CODEC_CHECKPOINT, device, snapshot=OUTPUT_DIR / "codec.pth"
    )
    model = DiffusionTransformer(
        latent_size=codec.latent_size,
        in_channels=codec.latent_channels,
        out_channels=2 * codec.latent_channels,
        num_classes=NUM_CLASSES,
    ).to(device)
    diffusion_config = {
        "num_steps": NUM_DIFFUSION_STEPS,
        "beta_start": BETA_START,
        "beta_end": BETA_END,
    }
    diffusion = LearnedVarianceDiffusion(**diffusion_config).to(device)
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
    recipe = training_recipe(
        loader,
        DATA_DIR,
        seed=SEED,
        augment=HORIZONTAL_FLIP,
        ema_decay=EMA_DECAY,
        task="dit",
        optimizer={
            "name": "AdamW",
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
        },
        codec=codec.checkpoint_reference,
        label_dropout=LABEL_DROPOUT,
        diffusion=diffusion_config,
        variance_weight=VARIANCE_WEIGHT,
    )
    run = TrainingRun(
        OUTPUT_DIR,
        models={"model": model, "ema": ema},
        optimizers={"optimizer": optimizer},
        recipe=recipe,
        resume_from=RESUME_FROM,
    )
    metrics = TrainingMetrics(
        run.training_dir,
        {
            "Total objective": ["loss"],
            "Noise MSE": ["mse"],
            "Unweighted variational term": ["vb"],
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
                algorithm={"task": "dit", "conditional": True},
                diffusion=diffusion_config,
                codec_reference=codec.checkpoint_reference,
                latent_scale=scale,
                data_root=DATA_DIR,
                augment=HORIZONTAL_FLIP,
            )
            metrics.save(epoch)
            run.save(epoch, metrics=metrics)


if __name__ == "__main__":
    main()
