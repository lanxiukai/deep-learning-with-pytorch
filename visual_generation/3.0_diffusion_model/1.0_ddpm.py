"""Learn epsilon prediction for DDPM with a fixed linear variance schedule.

Each epoch updates training/metrics.png (overall and timestep-binned MSE),
training/metrics.csv, and latest.pth. One progress bar tracks all optimizer updates.
Before training, training/noise_schedule.png shows the actual diffusion coefficients.
"""

import copy

import torch
import torch.nn.functional as F
from tqdm import tqdm

from dl_utils.diffusion.checkpoints import save_model
from dl_utils.diffusion.data import make_loader
from dl_utils.diffusion.ddpm import GaussianDiffusion
from dl_utils.diffusion.reporting import save_noise_schedule
from dl_utils.diffusion.unet import DiffusionUNet
from dl_utils.filesystem.directories import reset_dir
from dl_utils.filesystem.project_root import infer_project_root
from dl_utils.plot.curves import save_loss_panels
from dl_utils.runtime.devices import try_gpu
from dl_utils.training.ema import update_ema
from dl_utils.training.metrics import MetricAccumulator, save_metrics_csv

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
WEIGHT_DECAY = 0.0
EMA_DECAY = 0.999

# Fixed linear noise schedule; tune the endpoints together with the step count.
# These are training diffusion steps, separate from DDIM sampling steps.
NUM_DIFFUSION_STEPS = 1000
BETA_START = 1e-4
BETA_END = 0.02


def main():
    torch.manual_seed(SEED)
    training_dir = OUTPUT_DIR / "training"
    reset_dir(training_dir)
    device = try_gpu()
    model = DiffusionUNet(image_size=IMAGE_SIZE).to(device)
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
    save_noise_schedule(diffusion, training_dir / "noise_schedule.png")
    loader = make_loader(
        root=DATA_DIR,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
        augment=HORIZONTAL_FLIP,
    )
    bands = ("early", "middle", "late")
    history = {"epoch": [], "mse": []}
    for band in bands:
        history[f"mse_{band}"] = []
        history[f"examples_{band}"] = []
    with tqdm(
        total=EPOCHS * len(loader),
        desc=f"Epoch 1/{EPOCHS}",
        unit="batch",
        dynamic_ncols=True,
    ) as progress:
        for epoch in range(1, EPOCHS + 1):
            model.train()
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
                noisy = diffusion.q_sample(images, time_steps, noise)  # X_t (B, C, H, W)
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
                OUTPUT_DIR / "latest.pth",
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


if __name__ == "__main__":
    main()
