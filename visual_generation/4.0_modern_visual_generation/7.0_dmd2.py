"""DMD2: five online fake-score/GAN updates per stopped score-difference student update.

Training set: AFHQv2, 12,904 images (128x128 RGB; 3 classes).
Model size (default EDM teacher): 31.109 M total parameters (student only).
Auxiliary critic: 31.110 M parameters.

First train 2.0_edm.py, then set TEACHER_CHECKPOINT to its trained conditional
EDM weights. The teacher remains frozen during distillation.
"""

import copy

import torch
import torch.nn.functional as F
from tqdm import tqdm

from dl_utils.diffusion.checkpoints import load_model, save_model
from dl_utils.diffusion.data import make_loader
from dl_utils.diffusion.edm import (
    FakeScoreCritic,
    dm_surrogate,
    edm_noise_grid,
    student_rollout,
)
from dl_utils.filesystem.directories import reset_dir
from dl_utils.filesystem.project_root import infer_project_root
from dl_utils.runtime.devices import try_gpu
from dl_utils.training.artifacts import TrainingMetrics
from dl_utils.training.ema import update_ema

# Paths and data
DATA_DIR = infer_project_root() / "data/afhqv2-128"
OUTPUT_DIR = infer_project_root() / "output/diffusion/dmd2"
TEACHER_CHECKPOINT = infer_project_root() / "output/diffusion/edm/latest.pth"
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
AUXILIARY_UPDATES = 5
GAN_WEIGHT = 0.01
LOG_SIGMA_MEAN = -1.2
LOG_SIGMA_STD = 1.2
SIGMA_MIN = 0.002
SIGMA_MAX = 80.0
RHO = 7.0
STUDENT_STEPS = 1


def main():
    torch.manual_seed(SEED)
    training_dir = OUTPUT_DIR / "training"
    reset_dir(training_dir)
    device = try_gpu()
    teacher, _ = load_model(TEACHER_CHECKPOINT, device)
    model = copy.deepcopy(teacher).train().requires_grad_(True)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    critic = FakeScoreCritic(teacher).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    optimizer_aux = torch.optim.AdamW(
        critic.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    sigmas = edm_noise_grid(
        STUDENT_STEPS + 1, device, sigma_min=SIGMA_MIN, sigma_max=SIGMA_MAX, rho=RHO
    )[:-2]
    loader = make_loader(
        root=DATA_DIR,
        num_workers=NUM_WORKERS,
        augment=HORIZONTAL_FLIP,
        batch_size=BATCH_SIZE,
    )
    metrics = TrainingMetrics(
        training_dir,
        {
            "Student gradient surrogate (not KL)": ["loss", "dm"],
            "Student adversarial loss": ["generator_gan"],
            "Fake-score weighted MSE": ["score"],
            "Critic adversarial loss": ["discriminator"],
            "Score direction RMS": ["direction_rms"],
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
            for real, labels in loader:
                real, labels = real.to(device), labels.to(device)
                batch = len(real)
                for _ in range(AUXILIARY_UPDATES):
                    with torch.no_grad():
                        stage = torch.randint(len(sigmas), ()).item()
                        fake = student_rollout(
                            model, torch.randn_like(real), labels, sigmas, stop_at=stage
                        )
                    sigma = (
                        (
                            LOG_SIGMA_MEAN
                            + LOG_SIGMA_STD * torch.randn(batch, device=device)
                        )
                        .exp()
                        .clamp(SIGMA_MIN, SIGMA_MAX)
                    )
                    s = sigma[:, None, None, None]
                    noisy_fake = fake + s * torch.randn_like(real)
                    noisy_real = real + s * torch.randn_like(real)
                    critic.requires_grad_(True)
                    fake_prediction, fake_logits = critic(noisy_fake, sigma, labels)
                    _, real_logits = critic(noisy_real, sigma, labels)
                    weight = (sigma.square() + teacher.sigma_data**2) / (
                        sigma * teacher.sigma_data
                    ).square()
                    score_loss = (
                        weight * (fake_prediction - fake).square().flatten(1).mean(1)
                    ).mean()
                    discriminator_loss = (
                        F.softplus(fake_logits).mean() + F.softplus(-real_logits).mean()
                    )
                    optimizer_aux.zero_grad(set_to_none=True)
                    (score_loss + GAN_WEIGHT * discriminator_loss).backward()
                    optimizer_aux.step()
                    metrics.update(
                        batch, score=score_loss, discriminator=discriminator_loss
                    )

                # Freeze critic weights, while preserving the GAN derivative to its input.
                critic.requires_grad_(False)
                stage = torch.randint(len(sigmas), ()).item()
                generated = student_rollout(
                    model,
                    torch.randn_like(real),
                    labels,
                    sigmas,
                    stop_at=stage,
                    track_last=True,
                )
                sigma = (
                    (LOG_SIGMA_MEAN + LOG_SIGMA_STD * torch.randn(batch, device=device))
                    .exp()
                    .clamp(SIGMA_MIN, SIGMA_MAX)
                )
                noisy = generated + sigma[:, None, None, None] * torch.randn_like(real)
                with torch.no_grad():
                    real_denoised = teacher(noisy.detach(), sigma, labels)
                    fake_denoised = critic.denoiser(noisy.detach(), sigma, labels)
                dm, direction_rms = dm_surrogate(
                    generated, real_denoised, fake_denoised
                )
                _, logits = critic(noisy, sigma, labels)
                generator_gan = F.softplus(-logits).mean()
                loss = dm.mean() + GAN_WEIGHT * generator_gan
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                update_ema(ema, model, EMA_DECAY)
                metrics.update(
                    batch,
                    loss=loss,
                    dm=dm.mean(),
                    generator_gan=generator_gan,
                    direction_rms=direction_rms,
                )
                progress.set_postfix(metrics.postfix("loss", "score"), refresh=False)
                progress.update(1)
            save_model(
                OUTPUT_DIR / "latest.pth",
                ema,
                "edm",
                student_sigmas=sigmas.tolist(),
                data_root=DATA_DIR,
                augment=HORIZONTAL_FLIP,
            )
            metrics.save(epoch)


if __name__ == "__main__":
    main()
