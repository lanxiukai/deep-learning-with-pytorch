"""Training posterior calibration and held-out codec reconstruction metrics."""

import json

import torch
from torchvision.utils import save_image

from dl_utils.modern.kl_autoencoder import PerceptualLoss


@torch.no_grad()
def latent_statistics(model, loader, device):
    sums = torch.zeros(model.latent_channels, dtype=torch.float64, device=device)
    squares, variances = torch.zeros_like(sums), torch.zeros_like(sums)
    count = 0
    for images, _ in loader:
        mu, logvar = model.encode(images.to(device))
        mu, logvar = mu.double(), logvar.double()
        sums += mu.sum((0, 2, 3))
        squares += mu.square().sum((0, 2, 3))
        variances += logvar.exp().sum((0, 2, 3))
        count += mu.shape[0] * mu.shape[2] * mu.shape[3]
    mean = sums / count
    variance = squares / count - mean.square()
    # One global scale includes both posterior means and posterior randomness.
    return {
        "latent_scale": ((squares + variances) / count).mean().rsqrt().item(),
        "posterior_mean": mean.tolist(),
        "posterior_mean_std": variance.clamp_min(0).sqrt().tolist(),
        "posterior_std": (variances / count).sqrt().tolist(),
    }


@torch.no_grad()
def evaluate_reconstruction(model, loader, output_dir):
    torch.manual_seed(123)
    device = next(model.parameters()).device
    perceptual = PerceptualLoss().to(device)
    totals = {"l1": 0.0, "psnr": 0.0, "lpips": 0.0, "sample_lpips": 0.0}
    count = 0
    output_dir.mkdir(parents=True, exist_ok=True)
    for images, _ in loader:
        images = images.to(device)
        mean, random = model.reconstruct(images), model(images)[0]
        totals["l1"] += (mean - images).abs().flatten(1).mean(1).sum().item()
        mse = ((mean - images) / 2).square().flatten(1).mean(1)
        totals["psnr"] += (-10 * mse.clamp_min(1e-12).log10()).sum().item()
        totals["lpips"] += perceptual(mean, images).sum().item()
        totals["sample_lpips"] += perceptual(random, images).sum().item()
        if count == 0:
            save_image(
                torch.stack((images, mean, random), 1).flatten(0, 1).float().cpu(),
                output_dir / "reconstructions.png",
                nrow=3,
                normalize=True,
                value_range=(-1, 1),
            )
        count += len(images)
    metrics = {name: value / count for name, value in totals.items()}
    metrics["examples"] = count
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(metrics)
    return metrics
