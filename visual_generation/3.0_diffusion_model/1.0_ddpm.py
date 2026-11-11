"""Learn epsilon prediction for DDPM with a fixed linear variance schedule.

Training set: AFHQv2, 12,904 images (128x128 RGB; 3 classes).
Model size (default): 31.108 M total parameters.

Each epoch updates training/metrics.png (overall and timestep-binned MSE),
training/metrics.csv, and ema.pth. One progress bar tracks all optimizer updates.
Before training, training/noise_schedule.png shows the actual diffusion coefficients.
EMA DDIM training previews are disabled by default. A positive preview interval
enables fixed-noise previews at the first/last epoch and that interval.
Each epoch also saves full training state
to training.pth in the model root; RESUME_FROM resumes at the next epoch.
"""

import copy

import torch
import torch.nn.functional as F
from torchvision.utils import save_image
from tqdm import tqdm

from dl_utils.diffusion.checkpoints import save_model
from dl_utils.diffusion.data import make_loader
from dl_utils.diffusion.ddpm import GaussianDiffusion
from dl_utils.diffusion.reporting import save_noise_schedule
from dl_utils.diffusion.unet import TimeConditionedUNet
from dl_utils.filesystem.project_root import infer_project_root
from dl_utils.plot.curves import save_loss_panels
from dl_utils.runtime.devices import try_gpu
from dl_utils.runtime.randomness import set_seed
from dl_utils.training.ema import update_ema
from dl_utils.training.metrics import MetricAccumulator, save_metrics_csv
from dl_utils.training.session import TrainingSession

PROJECT_ROOT = infer_project_root()
DATA_DIR = PROJECT_ROOT / "data/afhqv2-128"
OUTPUT_DIR = PROJECT_ROOT / "output/diffusion/ddpm"

# Data configuration
IMAGE_SIZE = 128
BATCH_SIZE = 16
NUM_WORKERS = 4
HORIZONTAL_FLIP = True
SEED = 42

# Training configuration
EPOCHS = 100
LEARNING_RATE = 2e-4
# Keep 2e-4 through epoch 90; apply the factor from epoch 91 onward.
LR_DECAY_EPOCH = 90
LR_DECAY_FACTOR = 0.25
WEIGHT_DECAY = 0.0
EMA_DECAY = 0.999
# Optional: resume from OUTPUT_DIR / "training.pth".
RESUME_FROM = None

# Fixed linear noise schedule; tune the endpoints together with the step count.
# These are training diffusion steps, separate from DDIM sampling steps.
NUM_DIFFUSION_STEPS = 850
BETA_START = 1e-4
BETA_END = 0.017

# Set 0 to disable all training image previews, including the first/last epoch.
# A positive interval enables previews, separate from full generation evaluation.
PREVIEW_EVERY_EPOCHS = 0
NUM_PREVIEW = 4
PREVIEW_STEPS = 20
PREVIEW_SEED = 123


def _training_config(model, diffusion_config):
    """Record the recipe that must match when resuming training.

    The total epoch budget is saved separately by TrainingSession and may grow.
    """
    return {
        "task": "ddpm",
        "model_config": model.config(),
        "data_root": str(DATA_DIR),
        "image_size": IMAGE_SIZE,
        "batch_size": BATCH_SIZE,
        "num_workers": NUM_WORKERS,
        "horizontal_flip": HORIZONTAL_FLIP,
        "seed": SEED,
        "learning_rate": LEARNING_RATE,
        "lr_decay_epoch": LR_DECAY_EPOCH,
        "lr_decay_factor": LR_DECAY_FACTOR,
        "lr_schedule": "constant" if LR_DECAY_FACTOR == 1.0 else "step",
        "weight_decay": WEIGHT_DECAY,
        "ema_decay": EMA_DECAY,
        "diffusion": diffusion_config,
        "preview_every_epochs": PREVIEW_EVERY_EPOCHS,
        "num_preview": NUM_PREVIEW,
        "preview_steps": PREVIEW_STEPS,
        "preview_seed": PREVIEW_SEED,
    }


def main():
    set_seed(SEED)
    training_dir = OUTPUT_DIR / "training"
    device = try_gpu()
    model = TimeConditionedUNet(image_size=IMAGE_SIZE).to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    diffusion_config = {
        "num_steps": NUM_DIFFUSION_STEPS,
        "beta_start": BETA_START,
        "beta_end": BETA_END,
    }
    diffusion = GaussianDiffusion(**diffusion_config).to(device)
    loader = make_loader(
        root=DATA_DIR,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
        augment=HORIZONTAL_FLIP,
    )
    # An independent generator keeps preview setup off the training RNG.
    preview_generator = torch.Generator(device=device).manual_seed(PREVIEW_SEED)
    fixed_noise = torch.randn(
        NUM_PREVIEW,
        3,
        IMAGE_SIZE,
        IMAGE_SIZE,
        device=device,
        generator=preview_generator,
    )
    bands = ("early", "middle", "late")
    history = {"epoch": [], "mse": []}
    for band in bands:
        history[f"mse_{band}"] = []
        history[f"examples_{band}"] = []

    # Full epoch-boundary recovery, separate from the ema.pth export.
    session = TrainingSession(
        training_dir,
        total_epochs=EPOCHS,
        models={"model": model, "ema": ema},
        optimizers={"optimizer": optimizer},
        checkpoint_every_epochs=1,
        checkpoint_dir=OUTPUT_DIR,
        checkpoint_name="training.pth",
        metadata=_training_config(model, diffusion_config),
    )
    start_epoch, state = session.start(
        RESUME_FROM,
        initial_state={
            "history": history,
            "fixed_noise": fixed_noise.cpu(),
            "global_step": 0,
        },
    )
    history = state["history"]
    fixed_noise = state["fixed_noise"].to(device)
    save_noise_schedule(diffusion, training_dir / "noise_schedule.png")
    with tqdm(
        total=EPOCHS * len(loader),
        initial=state["global_step"],
        desc=f"Epoch {min(start_epoch, EPOCHS)}/{EPOCHS}",
        unit="batch",
        dynamic_ncols=True,
    ) as progress:
        for epoch in range(start_epoch, EPOCHS + 1):
            model.train()
            learning_rate = LEARNING_RATE * (
                LR_DECAY_FACTOR if epoch > LR_DECAY_EPOCH else 1.0
            )
            for group in optimizer.param_groups:
                group["lr"] = learning_rate
            progress.set_description(f"Epoch {epoch}/{EPOCHS}", refresh=False)
            metrics = MetricAccumulator(("mse",), device=device)
            band_sums = torch.zeros(3, device=device)
            band_counts = torch.zeros(3, device=device, dtype=torch.long)
            for images, _ in loader:
                images = images.to(device)  # X_0 (B, C, H, W)
                time_steps = torch.randint(
                    diffusion.num_steps, (len(images),), device=device
                )  # (B,), t ~ Unif[0, T)
                noise = torch.randn_like(images)  # epsilon ~ N(0,I) (B, C, H, W)
                noisy = diffusion.q_sample(
                    images, time_steps, noise
                )  # X_t (B, C, H, W)
                prediction = model(noisy, time_steps)  # prediction_epsilon (B, C, H, W)
                per_image_mse = (
                    F.mse_loss(prediction, noise, reduction="none").flatten(1).mean(1)
                )  # (B,)
                loss = per_image_mse.mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                update_ema(ema, model, EMA_DECAY)
                # Group by thirds of t / T, averaging over actual sampled images.
                band = time_steps * 3 // diffusion.num_steps
                band_sums.scatter_add_(0, band, per_image_mse.detach())
                band_counts += torch.bincount(band, minlength=3)
                metrics.add_batch_means((loss,), num_examples=len(images))
                progress.set_postfix(
                    mse=f"{metrics.compute_weighted_means()['mse']:.4f}", refresh=False
                )
                state["global_step"] += 1
                progress.update(1)
            history["epoch"].append(epoch)
            history["mse"].append(metrics.compute_weighted_means()["mse"])
            for band, total, count in zip(
                bands, band_sums.tolist(), band_counts.tolist(), strict=True
            ):
                # An unsampled band is missing data, not zero prediction error.
                history[f"mse_{band}"].append(total / count if count else float("nan"))
                history[f"examples_{band}"].append(count)
            save_model(
                OUTPUT_DIR / "ema.pth",
                ema,
                "unet",
                task="ddpm",
                data_root=DATA_DIR,
                augment=HORIZONTAL_FLIP,
                diffusion=diffusion_config,
            )
            save_metrics_csv(history, training_dir / "metrics.csv")
            save_loss_panels(
                history["epoch"],
                {
                    "Training noise prediction": {"Overall": history["mse"]},
                    "Training noise prediction by timestep": {
                        "Early (0 <= t/T < 1/3)": history["mse_early"],
                        "Middle (1/3 <= t/T < 2/3)": history["mse_middle"],
                        "Late (2/3 <= t/T < 1)": history["mse_late"],
                    },
                },
                training_dir / "metrics.png",
                ylabel="Noise MSE",
                marker="o",
            )
            # Deterministic EMA previews without gradient computation.
            if PREVIEW_EVERY_EPOCHS > 0 and (
                epoch == 1 or epoch % PREVIEW_EVERY_EPOCHS == 0 or epoch == EPOCHS
            ):
                generated = diffusion.sample(
                    ema, fixed_noise, method="ddim", steps=PREVIEW_STEPS, eta=0.0
                )
                save_image(
                    generated,
                    training_dir / f"epoch_{epoch:04d}.png",
                    nrow=NUM_PREVIEW,
                    normalize=True,
                    value_range=(-1, 1),
                )
            session.checkpoint(epoch, state)


if __name__ == "__main__":
    main()
