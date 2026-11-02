"""DMD2: five online fake-score/GAN updates per stopped score-difference student update.

Training set: AFHQv2, 12,904 images (128x128 RGB; 3 classes).
Model size (default EDM teacher): 31.109 M total parameters (student only).
Auxiliary critic: 31.110 M parameters.

First train 2.0_edm.py, then set TEACHER_CHECKPOINT to its trained conditional
EDM weights. The teacher remains frozen during distillation.

Train separate one-step and four-step students by setting STUDENT_STEPS to 1
and 4 and choosing a different OUTPUT_DIR for each run. The training sigma
grid is part of the checkpoint; evaluation must reuse that grid.
"""

import copy

import torch
import torch.nn.functional as F
from tqdm import tqdm

from dl_utils.diffusion import checkpoints
from dl_utils.diffusion.checkpoints import (
    checkpoint_reference,
    load_model,
    save_model,
    snapshot_checkpoint,
)
from dl_utils.diffusion.data import NUM_CLASSES, make_loader
from dl_utils.diffusion.edm import (
    FakeScoreCritic,
    dm_surrogate,
    edm_noise_grid,
    student_rollout,
    validate_edm_teacher,
)
from dl_utils.diffusion.training import TrainingRun
from dl_utils.filesystem.project_root import infer_project_root
from dl_utils.runtime.devices import try_gpu
from dl_utils.training.artifacts import TrainingMetrics
from dl_utils.training.ema import update_ema

# Paths and data
DATA_DIR = infer_project_root() / "data/afhqv2-128"
OUTPUT_DIR = infer_project_root() / "output/diffusion/dmd2"
RESUME_FROM = None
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
INPUT_MODE = "student_rollout"  # real_noisy is the training-input ablation.


def main():
    torch.manual_seed(SEED)
    device = try_gpu()
    teacher, teacher_state = load_model(TEACHER_CHECKPOINT, device)
    loader = make_loader(
        root=DATA_DIR,
        num_workers=NUM_WORKERS,
        augment=HORIZONTAL_FLIP,
        batch_size=BATCH_SIZE,
    )
    validate_edm_teacher(
        teacher,
        teacher_state,
        num_classes=NUM_CLASSES,
        classes=getattr(loader.dataset, "classes", None),
    )
    if not isinstance(AUXILIARY_UPDATES, int) or AUXILIARY_UPDATES < 1:
        raise ValueError("AUXILIARY_UPDATES must be positive.")
    if GAN_WEIGHT < 0 or LOG_SIGMA_STD <= 0:
        raise ValueError("Require GAN_WEIGHT >= 0 and LOG_SIGMA_STD > 0.")
    if INPUT_MODE not in ("student_rollout", "real_noisy"):
        raise ValueError("INPUT_MODE must be student_rollout or real_noisy.")
    teacher_reference = checkpoint_reference(TEACHER_CHECKPOINT, teacher_state)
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
    if not isinstance(STUDENT_STEPS, int) or STUDENT_STEPS < 1:
        raise ValueError("STUDENT_STEPS must be positive.")
    recipe = {
        "task": "dmd2",
        "data": checkpoints.data_config(root=DATA_DIR, augment=HORIZONTAL_FLIP),
        "conditional": True,
        "model_config": model.config(),
        "teacher_reference": teacher_reference,
        "seed": SEED,
        "batch_size": BATCH_SIZE,
        "num_workers": NUM_WORKERS,
        "horizontal_flip": HORIZONTAL_FLIP,
        "optimizer": {
            "name": "AdamW",
            "lr": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
        },
        "auxiliary_optimizer": {
            "name": "AdamW",
            "lr": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
        },
        "ema_decay": EMA_DECAY,
        "auxiliary_updates_per_student": AUXILIARY_UPDATES,
        "generator_gan_weight": GAN_WEIGHT,
        "discriminator_gan_weight": GAN_WEIGHT,
        "fake_score_noise": {
            "name": "clamped log_normal",
            "mean": LOG_SIGMA_MEAN,
            "std": LOG_SIGMA_STD,
            "min": SIGMA_MIN,
            "max": SIGMA_MAX,
        },
        "distribution_matching_noise": {
            "name": "clamped log_normal",
            "mean": LOG_SIGMA_MEAN,
            "std": LOG_SIGMA_STD,
            "min": SIGMA_MIN,
            "max": SIGMA_MAX,
        },
        "gan_noise": "same evaluation sigma as the fake-score/DM branch; independent image noise",
        "student_sigmas": sigmas.tolist(),
        "rho": RHO,
        "stage_sampling": "uniform",
        "student_input": INPUT_MODE,
        "rollout_gradient": "selected stage only; preceding student stages stopped",
        "fake_score_objective": "EDM weighted MSE against stopped current student images",
        "dm_direction": "(fake_denoised - teacher_denoised) / stopped mean absolute teacher residual",
        "dm_normalizer_min": 1e-5,
        "adversarial_objective": "non-saturating logistic; shared fake-score features",
        "classifier_free_guidance": False,
        "paired_regression": False,
    }
    snapshot_checkpoint(
        TEACHER_CHECKPOINT, OUTPUT_DIR / "teacher.pth", expected=teacher_reference
    )
    run = TrainingRun(
        OUTPUT_DIR,
        models={"model": model, "ema": ema, "critic": critic},
        optimizers={"optimizer": optimizer, "optimizer_aux": optimizer_aux},
        recipe=recipe,
        resume_from=RESUME_FROM,
    )
    metrics = TrainingMetrics(
        run.training_dir,
        {
            "Student gradient surrogate (not KL)": ["loss", "dm"],
            "Student adversarial loss": ["generator_gan"],
            "Fake-score weighted MSE": ["score"],
            "Critic adversarial loss": ["discriminator"],
            "Score direction RMS": ["direction_rms"],
        },
    )
    run.restore_metrics(metrics)
    step = run.state.get("step", 0)
    auxiliary_step = run.state.get("auxiliary_step", 0)
    with tqdm(
        total=max(0, EPOCHS - run.start_epoch) * len(loader),
        desc=f"Epoch 1/{EPOCHS}",
        unit="batch",
        dynamic_ncols=True,
    ) as progress:
        for epoch in range(run.start_epoch + 1, EPOCHS + 1):
            model.train()
            critic.train()
            progress.set_description(f"Epoch {epoch}/{EPOCHS}", refresh=False)
            metrics.reset()
            for real, labels in loader:
                real, labels = real.to(device), labels.to(device)
                batch = len(real)
                for _ in range(AUXILIARY_UPDATES):
                    with torch.no_grad():
                        stage = int(torch.randint(len(sigmas), ()).item())
                        if INPUT_MODE == "student_rollout":
                            fake = student_rollout(
                                model,
                                torch.randn_like(real),
                                labels,
                                sigmas,
                                stop_at=stage,
                            )
                        else:
                            fake = model(
                                real + sigmas[stage] * torch.randn_like(real),
                                sigmas[stage].expand(batch),
                                labels,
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
                    weight = (sigma.square() + teacher.sigma_data**2) / (
                        sigma * teacher.sigma_data
                    ).square()
                    score_loss = (
                        weight * (fake_prediction - fake).square().flatten(1).mean(1)
                    ).mean()
                    discriminator_loss = score_loss.new_zeros(())
                    if GAN_WEIGHT:
                        _, real_logits = critic(noisy_real, sigma, labels)
                        discriminator_loss = (
                            F.softplus(fake_logits).mean()
                            + F.softplus(-real_logits).mean()
                        )
                    optimizer_aux.zero_grad(set_to_none=True)
                    (score_loss + GAN_WEIGHT * discriminator_loss).backward()
                    optimizer_aux.step()
                    auxiliary_step += 1
                    metrics.update(
                        batch, score=score_loss, discriminator=discriminator_loss
                    )

                # Freeze critic weights, while preserving the GAN derivative to its input.
                critic.requires_grad_(False)
                stage = int(torch.randint(len(sigmas), ()).item())
                if INPUT_MODE == "student_rollout":
                    generated = student_rollout(
                        model,
                        torch.randn_like(real),
                        labels,
                        sigmas,
                        stop_at=stage,
                        track_last=True,
                    )
                else:
                    generated = model(
                        real + sigmas[stage] * torch.randn_like(real),
                        sigmas[stage].expand(batch),
                        labels,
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
                generator_gan = generated.new_zeros(())
                if GAN_WEIGHT:
                    _, logits = critic(noisy, sigma, labels)
                    generator_gan = F.softplus(-logits).mean()
                loss = dm.mean() + GAN_WEIGHT * generator_gan
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                update_ema(ema, model, EMA_DECAY)
                step += 1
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
                algorithm=recipe,
                teacher_reference=teacher_reference,
                teacher_checkpoint="teacher.pth",
            )
            metrics.save(epoch)
            run.save(epoch, metrics=metrics, step=step, auxiliary_step=auxiliary_step)


if __name__ == "__main__":
    main()
