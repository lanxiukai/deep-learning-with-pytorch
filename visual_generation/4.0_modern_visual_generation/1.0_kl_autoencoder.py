"""Train the f=8 KL codec with L1, LPIPS, KL and delayed PatchGAN losses.

Training set: AFHQv2, 12,904 images (128x128 RGB; 3 classes).
Model size (default): 3.617 M total parameters (autoencoder).
Auxiliary discriminator: 0.661 M parameters.

Prepare the AFHQv2 cache with tool_scripts/download_dataset.py --dataset afhqv2.
LPIPS requires pretrained weights. Latent generators record this codec's exact
checkpoint identity; preserve its checkpoint when continuing codec training.
"""

import copy

import torch
import torch.nn.functional as F
from tqdm import tqdm

from dl_utils.diffusion import checkpoints as checkpoint_io
from dl_utils.diffusion.checkpoints import save_model
from dl_utils.diffusion.data import make_loader
from dl_utils.diffusion.kl_autoencoder import (
    KLPerceptualAutoencoder,
    PatchDiscriminator,
    PerceptualLoss,
    latent_statistics,
)
from dl_utils.diffusion.training import TrainingRun
from dl_utils.filesystem.project_root import infer_project_root
from dl_utils.runtime.devices import try_gpu
from dl_utils.training.artifacts import TrainingMetrics
from dl_utils.training.ema import update_ema

# Paths and data
DATA_DIR = infer_project_root() / "data/afhqv2-128"
OUTPUT_DIR = infer_project_root() / "output/diffusion/kl_autoencoder"
BATCH_SIZE = 16
NUM_WORKERS = 4
HORIZONTAL_FLIP = True
SEED = 42

# Training configuration
EPOCHS = 100
LEARNING_RATE = 2e-4
WEIGHT_DECAY = 0.0
EMA_DECAY = 0.999
RESUME_FROM = None  # Path to training.pth for an exact epoch-boundary resume.

# Algorithm configuration
ADAM_BETAS = (0.5, 0.9)
LPIPS_WEIGHT = 1.0
KL_WEIGHT = 1e-6
ADVERSARIAL_WEIGHT = 0.1
CALIBRATION_IMAGES = 2020
DISCRIMINATOR_START = 10000


def main():
    torch.manual_seed(SEED)
    device = try_gpu()
    model = KLPerceptualAutoencoder().to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    discriminator = PatchDiscriminator().to(device)
    perceptual = PerceptualLoss().to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        betas=ADAM_BETAS,
        weight_decay=WEIGHT_DECAY,
    )
    optimizer_d = torch.optim.Adam(
        discriminator.parameters(),
        lr=LEARNING_RATE,
        betas=ADAM_BETAS,
        weight_decay=WEIGHT_DECAY,
    )
    loader = make_loader(
        root=DATA_DIR,
        num_workers=NUM_WORKERS,
        augment=HORIZONTAL_FLIP,
        batch_size=BATCH_SIZE,
    )
    recipe = {
        "data": checkpoint_io.data_config(root=DATA_DIR, augment=HORIZONTAL_FLIP),
        "num_workers": NUM_WORKERS,
        "task": "kl_autoencoder",
        "seed": SEED,
        "batch_size": BATCH_SIZE,
        "model": model.config(),
        "discriminator": discriminator.config(),
        "optimizer": {
            "name": "Adam",
            "learning_rate": LEARNING_RATE,
            "betas": list(ADAM_BETAS),
            "weight_decay": WEIGHT_DECAY,
        },
        "ema_decay": EMA_DECAY,
        "horizontal_flip": HORIZONTAL_FLIP,
        "objective": {
            "reconstruction": "l1",
            "lpips_weight": LPIPS_WEIGHT,
            "kl_weight": KL_WEIGHT,
            "adversarial_weight": ADVERSARIAL_WEIGHT,
            "discriminator_start": DISCRIMINATOR_START,
        },
        "calibration_images": CALIBRATION_IMAGES,
        "latent_encoding": "diagonal Gaussian posterior sample",
    }
    run = TrainingRun(
        OUTPUT_DIR,
        models={"model": model, "ema": ema, "discriminator": discriminator},
        optimizers={"optimizer": optimizer, "discriminator_optimizer": optimizer_d},
        recipe=recipe,
        resume_from=RESUME_FROM,
    )
    step = run.state.get("step", 0)
    metrics = TrainingMetrics(
        run.training_dir,
        {
            "Generator objective": ["loss"],
            "Reconstruction": ["l1", "lpips"],
            "Unweighted KL": ["kl"],
            "Adversarial objectives": ["adversarial", "discriminator"],
            "EMA latent scale": ["latent_scale"],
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
            for images, _ in loader:
                images = images.to(device)
                discriminator.requires_grad_(False)
                reconstruction, mu, logvar, _ = model(images)
                l1 = F.l1_loss(reconstruction, images)
                lpips = perceptual(reconstruction, images).mean()
                kl = (
                    0.5
                    * (mu.square() + logvar.exp() - 1 - logvar).flatten(1).sum(1).mean()
                )
                adversarial = (
                    -discriminator(reconstruction).mean()
                    if step >= DISCRIMINATOR_START
                    else images.new_zeros(())
                )
                loss = (
                    l1
                    + LPIPS_WEIGHT * lpips
                    + KL_WEIGHT * kl
                    + ADVERSARIAL_WEIGHT * adversarial
                )
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

                if step >= DISCRIMINATOR_START:
                    discriminator.requires_grad_(True)
                    real_logits = discriminator(images)
                    fake_logits = discriminator(reconstruction.detach())
                    d_loss = (
                        F.relu(1 - real_logits).mean() + F.relu(1 + fake_logits).mean()
                    )
                    optimizer_d.zero_grad(set_to_none=True)
                    d_loss.backward()
                    optimizer_d.step()
                    metrics.update(len(images), discriminator=d_loss)
                update_ema(ema, model, EMA_DECAY)
                step += 1
                metrics.update(
                    len(images),
                    loss=loss,
                    l1=l1,
                    lpips=lpips,
                    kl=kl,
                    adversarial=adversarial,
                )
                progress.set_postfix(metrics.postfix("loss", "l1"), refresh=False)
                progress.update(1)
            # Calibrate the exact EMA codec on unaugmented training images.
            calibration = make_loader(
                root=DATA_DIR,
                num_workers=NUM_WORKERS,
                batch_size=BATCH_SIZE,
                augment=False,
                shuffle=False,
                limit=CALIBRATION_IMAGES,
            )
            statistics = latent_statistics(ema, calibration, device)
            metrics.update(1, latent_scale=statistics["latent_scale"])
            save_model(
                OUTPUT_DIR / "latest.pth",
                ema,
                "autoencoder",
                algorithm=recipe,
                latent_scale=statistics["latent_scale"],
                latent_statistics=statistics,
                data_root=DATA_DIR,
                augment=HORIZONTAL_FLIP,
            )
            metrics.save(epoch)
            run.save(epoch, metrics=metrics, step=step, latent_statistics=statistics)


if __name__ == "__main__":
    main()
