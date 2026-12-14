"""Train the f=8 KL codec with L1, LPIPS, KL and delayed PatchGAN losses.

Training set: AFHQv2, 12,904 images (128x128 RGB; 3 classes).
Model size (default): 3.617 M total parameters (autoencoder).
The codec uses a four-channel latent grid at one eighth the input height and width.
PatchGAN has 0.661 M parameters, bringing the trainable total to 4.278 M.
The VGG LPIPS network has 14.716 M frozen parameters.

Prepare the AFHQv2 cache with tool_scripts/download_dataset.py --dataset afhqv2.
Each epoch saves training.pth and training/metrics.{csv,png}. At the end,
calibrate the EMA codec and export latest.pth for the latent generators.
"""

import copy

import torch
import torch.nn.functional as F
from tqdm import tqdm

from dl_utils.diffusion.checkpoints import save_model
from dl_utils.diffusion.data import make_loader
from dl_utils.diffusion.kl_autoencoder import (
    KLPerceptualAutoencoder,
    PatchDiscriminator,
    PerceptualLoss,
    calibrate_latent_scale,
)
from dl_utils.diffusion.training import TrainingRun, training_recipe
from dl_utils.filesystem.project_root import infer_project_root
from dl_utils.gan.training import discriminator_hinge_loss
from dl_utils.runtime.devices import try_gpu
from dl_utils.training.artifacts import TrainingMetrics
from dl_utils.training.ema import update_ema
from dl_utils.vae.vae_common import diagonal_gaussian_kl_from_logvar

# Paths and data
DATA_DIR = infer_project_root() / "data/afhqv2-128"
OUTPUT_DIR = infer_project_root() / "output/diffusion/kl_autoencoder"
BATCH_SIZE = 16
NUM_WORKERS = 4
HORIZONTAL_FLIP = True
SEED = 42

# Training configuration
EPOCHS = 24
LEARNING_RATE = 2e-4
WEIGHT_DECAY = 0.0
EMA_DECAY = 0.999
RESUME_FROM = None  # Path to training.pth for an exact epoch-boundary resume.

# Algorithm configuration
ADAM_BETAS = (0.5, 0.9)
LPIPS_WEIGHT = 1.0
KL_WEIGHT = 1e-6
ADVERSARIAL_WEIGHT = 0.001
CALIBRATION_IMAGES = 2020
DISCRIMINATOR_START = 10000


def _export_codec(ema, device):
    calibration = make_loader(
        root=DATA_DIR,
        num_workers=NUM_WORKERS,
        batch_size=BATCH_SIZE,
        augment=False,
        shuffle=False,
        limit=CALIBRATION_IMAGES,
    )
    # Isolate the calibration loader's seed draw from the training RNG.
    with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
        scale = calibrate_latent_scale(ema, calibration, device)
    save_model(
        OUTPUT_DIR / "latest.pth",
        ema,
        "autoencoder",
        algorithm={"task": "kl_autoencoder"},
        latent_scale=scale,
        data_root=DATA_DIR,
        augment=HORIZONTAL_FLIP,
    )


def _kl_loss(mu, logvar):
    """Sum posterior KL to N(0, I) per image and average across the batch."""
    elementwise_kl = diagonal_gaussian_kl_from_logvar(mu, logvar)
    # (B, C_z, h, w) -> (B, C_z * h * w) -> (B,) -> scalar KL.
    return elementwise_kl.flatten(1).sum(1).mean()


def _discriminator_loss(discriminator, images, reconstruction):
    """Compute the PatchGAN hinge loss for real and reconstructed images."""
    real_logits = discriminator(images)
    # Detach reconstructions so this update trains PatchGAN alone.
    fake_logits = discriminator(reconstruction.detach())
    # Both outputs are (B, 1, 16, 16) with the default resolution.
    # Hinge loss targets real patch scores >= 1 and fake scores <= -1.
    return discriminator_hinge_loss(real_logits, fake_logits)


def main():
    # Seed model initialization, data shuffling, and posterior sampling.
    torch.manual_seed(SEED)
    device = try_gpu()
    model = KLPerceptualAutoencoder().to(device)
    # Track an EMA copy in evaluation mode for export.
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    discriminator = PatchDiscriminator().to(device)
    # LPIPS supplies a fixed feature distance for the reconstruction loss.
    perceptual = PerceptualLoss().to(device)

    # Keep separate Adam state for the codec and PatchGAN updates.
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
    # Load normalized RGB images from the training split with optional flips.
    loader = make_loader(
        root=DATA_DIR,
        num_workers=NUM_WORKERS,
        augment=HORIZONTAL_FLIP,
        batch_size=BATCH_SIZE,
    )
    # Record data, loader, and objective settings for validation on resume.
    recipe = training_recipe(
        loader,
        DATA_DIR,
        seed=SEED,
        augment=HORIZONTAL_FLIP,
        ema_decay=EMA_DECAY,
        task="kl_autoencoder",
        optimizer={
            "name": "Adam",
            "learning_rate": LEARNING_RATE,
            "betas": list(ADAM_BETAS),
            "weight_decay": WEIGHT_DECAY,
        },
        objective={
            "reconstruction": "l1",
            "lpips_weight": LPIPS_WEIGHT,
            "kl_weight": KL_WEIGHT,
            "adversarial_weight": ADVERSARIAL_WEIGHT,
            "discriminator_start": DISCRIMINATOR_START,
        },
        calibration_images=CALIBRATION_IMAGES,
    )
    # Restore model weights, optimizer state, and RNG when resuming.
    run = TrainingRun(
        OUTPUT_DIR,
        models={"model": model, "ema": ema, "discriminator": discriminator},
        optimizers={"optimizer": optimizer, "discriminator_optimizer": optimizer_d},
        recipe=recipe,
        resume_from=RESUME_FROM,
    )
    # Restore the codec update count that controls the adversarial warm-up.
    step = run.state["step"] if run.start_epoch else 0
    metrics = TrainingMetrics(
        run.training_dir,
        {
            "Generator objective": ["loss"],
            "Reconstruction": ["l1", "lpips"],
            "Unweighted KL": ["kl"],
            "Adversarial objectives": ["adversarial", "discriminator"],
        },
    )
    # Restore the saved metric history before accumulating a new epoch.
    run.restore_metrics(metrics)
    # EPOCHS is the total budget, including epochs completed before resume.
    with tqdm(
        total=max(0, EPOCHS - run.start_epoch) * len(loader),
        desc=f"Epoch 1/{EPOCHS}",
        unit="batch",
        dynamic_ncols=True,
    ) as progress:
        for epoch in range(run.start_epoch + 1, EPOCHS + 1):
            model.train()
            progress.set_description(f"Epoch {epoch}/{EPOCHS}", refresh=False)
            # Start fresh metric sums and counts for this epoch.
            metrics.reset()
            for images, _ in loader:
                images = images.to(device)
                # Freeze PatchGAN weights during the codec update while
                # allowing gradients through its scores to the reconstruction.
                discriminator.requires_grad_(False)
                # Decode a posterior draw. By default, the RGB reconstruction
                # is (B, 3, 128, 128) and mu and logvar are (B, 4, 16, 16).
                reconstruction, mu, logvar, _ = model(images)
                # Use the input images as targets for pixel L1 and VGG feature distance.
                l1 = F.l1_loss(reconstruction, images)
                lpips = perceptual(reconstruction, images).mean()
                kl = _kl_loss(mu, logvar)
                # Use a scalar zero on the image device during warm-up.
                # After warm-up, reward higher PatchGAN scores on reconstructions.
                adversarial = (
                    -discriminator(reconstruction).mean()
                    if step >= DISCRIMINATOR_START
                    else images.new_zeros(())
                )
                # Apply the configured weights to the scalar codec loss terms.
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
                    d_loss = _discriminator_loss(discriminator, images, reconstruction)
                    optimizer_d.zero_grad(set_to_none=True)
                    d_loss.backward()
                    optimizer_d.step()
                    metrics.update(len(images), discriminator=d_loss)
                # Advance the EMA and step count once per codec update.
                update_ema(ema, model, EMA_DECAY)
                step += 1
                # Weight batch means by image count to get epoch averages.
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
            if epoch == EPOCHS:
                # Export the EMA codec with its calibrated latent scale.
                _export_codec(ema, device)
            # Write the loss curves and save complete state for later resumption.
            metrics.save(epoch)
            run.save(epoch, metrics=metrics, step=step)


if __name__ == "__main__":
    main()
