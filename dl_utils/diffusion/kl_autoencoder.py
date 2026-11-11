"""KL codec, perceptual/adversarial blocks, latent calibration and evaluation."""

import json

import torch
from torch import nn
from torchvision.utils import save_image
from tqdm import tqdm

from dl_utils.diffusion.evaluation import prepare_evaluation_dir
from dl_utils.diffusion.reporting import evaluation_metric_limits
from dl_utils.plot.curves import save_metric_summary


def groups(channels):
    return next(g for g in range(min(32, channels), 0, -1) if channels % g == 0)


class ImageResidual(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.net = nn.Sequential(
            nn.GroupNorm(groups(channels), channels),
            nn.SiLU(),
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.GroupNorm(groups(channels), channels),
            nn.SiLU(),
            nn.Conv2d(channels, channels, 3, padding=1),
        )

    def forward(self, x):
        return x + self.net(x)


class KLPerceptualAutoencoder(nn.Module):
    def __init__(
        self,
        *,
        latent_channels=4,
        hidden_channels=128,
        downsample_steps=3,
        image_size=128,
    ):
        super().__init__()
        if downsample_steps < 0 or image_size % 2**downsample_steps:
            raise ValueError(
                "image_size must be divisible by the codec downsampling factor."
            )
        self.latent_channels, self.image_size = latent_channels, image_size
        self.latent_size = image_size // 2**downsample_steps
        self._config = {
            "latent_channels": latent_channels,
            "hidden_channels": hidden_channels,
            "downsample_steps": downsample_steps,
            "image_size": image_size,
        }
        encoder: list[nn.Module] = [nn.Conv2d(3, hidden_channels, 3, padding=1)]
        for _ in range(downsample_steps):
            encoder.extend(
                [
                    ImageResidual(hidden_channels),
                    nn.Conv2d(hidden_channels, hidden_channels, 4, 2, 1),
                ]
            )
        encoder.extend(
            [
                ImageResidual(hidden_channels),
                nn.GroupNorm(groups(hidden_channels), hidden_channels),
                nn.SiLU(),
                nn.Conv2d(hidden_channels, 2 * latent_channels, 3, padding=1),
            ]
        )
        self.encoder = nn.Sequential(*encoder)
        decoder: list[nn.Module] = [
            nn.Conv2d(latent_channels, hidden_channels, 3, padding=1)
        ]
        for _ in range(downsample_steps):
            decoder.extend(
                [
                    ImageResidual(hidden_channels),
                    nn.Upsample(scale_factor=2, mode="nearest"),
                    nn.Conv2d(hidden_channels, hidden_channels, 3, padding=1),
                ]
            )
        decoder.extend(
            [
                ImageResidual(hidden_channels),
                nn.GroupNorm(groups(hidden_channels), hidden_channels),
                nn.SiLU(),
                nn.Conv2d(hidden_channels, 3, 3, padding=1),
                nn.Tanh(),
            ]
        )
        self.decoder = nn.Sequential(*decoder)

    def config(self):
        return self._config

    def encode(self, images):
        mu, logvar = self.encoder(images).chunk(2, dim=1)
        return mu, logvar.clamp(-12, 12)

    def encode_latent(self, images, *, latent_scale=1.0):
        mu, logvar = self.encode(images)
        return (mu + (0.5 * logvar).exp() * torch.randn_like(mu)) * latent_scale

    def decode_latent(self, z, *, latent_scale=1.0):
        return self.decoder(z / latent_scale)

    def reconstruct(self, images):
        return self.decoder(self.encode(images)[0])

    def forward(self, images):
        mu, logvar = self.encode(images)
        z = mu + (0.5 * logvar).exp() * torch.randn_like(mu)
        return self.decoder(z), mu, logvar, z


class PatchDiscriminator(nn.Module):
    def __init__(self, width=64):
        super().__init__()
        self._config = {"width": width}
        self.net = nn.Sequential(
            nn.Conv2d(3, width, 4, 2, 1),
            nn.LeakyReLU(0.2),
            nn.Conv2d(width, 2 * width, 4, 2, 1),
            nn.LeakyReLU(0.2),
            nn.Conv2d(2 * width, 4 * width, 4, 2, 1),
            nn.LeakyReLU(0.2),
            nn.Conv2d(4 * width, 1, 3, padding=1),
        )

    def config(self):
        return dict(self._config)

    def forward(self, x):
        return self.net(x)


class PerceptualLoss(nn.Module):
    """Learned LPIPS; frozen weights, but gradients still reach the reconstruction."""

    def __init__(self):
        super().__init__()
        import lpips

        self.metric = lpips.LPIPS(net="vgg", verbose=False).eval().requires_grad_(False)

    def forward(self, prediction, target):
        return self.metric(prediction.float(), target.float()).flatten(1).mean(1)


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
def evaluate_reconstruction(
    model,
    loader,
    output_dir,
    *,
    seed=123,
    num_preview=16,
    metadata=None,
):
    output_dir = prepare_evaluation_dir(output_dir)
    torch.manual_seed(seed)
    device = next(model.parameters()).device
    perceptual = PerceptualLoss().to(device)
    totals = {"l1": 0.0, "psnr": 0.0, "lpips": 0.0, "sample_lpips": 0.0}
    count = 0
    with tqdm(
        total=len(loader),
        desc="Reconstruction evaluation",
        unit="batch",
        dynamic_ncols=True,
    ) as progress:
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
                    torch.stack(
                        (
                            images[:num_preview],
                            mean[:num_preview],
                            random[:num_preview],
                        ),
                        1,
                    )
                    .flatten(0, 1)
                    .float()
                    .cpu(),
                    output_dir / "reconstructions.png",
                    nrow=3,
                    normalize=True,
                    value_range=(-1, 1),
                )
            count += len(images)
            progress.set_postfix(
                l1=f"{totals['l1'] / count:.4f}",
                psnr=f"{totals['psnr'] / count:.4f}",
                refresh=False,
            )
            progress.update(1)
        metrics = {name: value / count for name, value in totals.items()}
        metrics["examples"] = count
        (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
        (output_dir / "protocol.json").write_text(
            json.dumps(
                {
                    "seed": seed,
                    "posterior": "mean and random sample",
                    "range": [-1, 1],
                    **(metadata or {}),
                },
                indent=2,
            )
            + "\n"
        )
        save_metric_summary(
            metrics, output_dir, limits=evaluation_metric_limits(metrics)
        )
        return metrics
