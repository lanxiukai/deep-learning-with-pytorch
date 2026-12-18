"""KL codec, perceptual and adversarial training blocks, and latent scale."""

import warnings

import torch
from torch import nn


def _sample_posterior(mu, logvar):
    # Convert log-variance to standard deviation and sample with standard-normal noise.
    # Reparameterization lets gradients reach both mu and logvar.
    return mu + (0.5 * logvar).exp() * torch.randn_like(mu)


def groups(channels):
    # Scan down from min(32, channels) for the largest divisor of channels.
    # This lets GroupNorm split the channels into equal-sized groups.
    return next(g for g in range(min(32, channels), 0, -1) if channels % g == 0)


class ImageResidual(nn.Module):
    def __init__(self, channels):
        super().__init__()
        # Normalize and activate before each convolution. Padding preserves
        # (B, C, H, W) so the residual can be added to the shortcut.
        self.net = nn.Sequential(
            nn.GroupNorm(groups(channels), channels),
            nn.SiLU(),
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.GroupNorm(groups(channels), channels),
            nn.SiLU(),
            nn.Conv2d(channels, channels, 3, padding=1),
        )

    def forward(self, x):
        # Carry the input features through the identity shortcut.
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
        # Each downsampling step halves the spatial dimensions. With the defaults,
        # (B, 3, 128, 128) images map to (B, 4, 16, 16) latents.
        self.latent_channels, self.image_size = latent_channels, image_size
        self.latent_size = image_size // 2**downsample_steps
        self._config = {
            "latent_channels": latent_channels,
            "hidden_channels": hidden_channels,
            "downsample_steps": downsample_steps,
            "image_size": image_size,
        }

        # Project RGB to hidden_channels at the original resolution.
        encoder: list[nn.Module] = [nn.Conv2d(3, hidden_channels, 3, padding=1)]
        # Refine features at each scale, then downsample with a stride-2 convolution.
        for _ in range(downsample_steps):
            encoder.extend(
                [
                    ImageResidual(hidden_channels),
                    nn.Conv2d(hidden_channels, hidden_channels, 4, 2, 1),
                ]
            )
        # The Gaussian head outputs (B, 2*C_z, h, w), concatenating C_z means
        # and C_z log-variances at each latent location.
        encoder.extend(
            [
                ImageResidual(hidden_channels),
                nn.GroupNorm(groups(hidden_channels), hidden_channels),
                nn.SiLU(),
                nn.Conv2d(hidden_channels, 2 * latent_channels, 3, padding=1),
            ]
        )
        self.encoder = nn.Sequential(*encoder)

        # Project (B, C_z, h, w) latents to hidden_channels for decoding.
        decoder: list[nn.Module] = [
            nn.Conv2d(latent_channels, hidden_channels, 3, padding=1)
        ]
        # Double the spatial resolution at each stage and convolve the upsampled features.
        for _ in range(downsample_steps):
            decoder.extend(
                [
                    ImageResidual(hidden_channels),
                    nn.Upsample(scale_factor=2, mode="nearest"),
                    nn.Conv2d(hidden_channels, hidden_channels, 3, padding=1),
                ]
            )
        # Project back to (B, 3, H, W). Tanh matches the training image range [-1, 1].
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
        # Return the constructor settings saved alongside the weights.
        return self._config

    def encode(self, images):
        # Split the posterior parameters along channels into two (B, C_z, h, w) tensors.
        mu, logvar = self.encoder(images).chunk(2, dim=1)
        # Bound the log-variance before exponentiation in sampling and the KL term.
        return mu, logvar.clamp(-12, 12)

    def encode_latent(self, images, *, latent_scale=1.0):
        # Apply the calibrated scale to a posterior sample for the latent generator.
        mu, logvar = self.encode(images)
        return _sample_posterior(mu, logvar) * latent_scale

    def decode_latent(self, z, *, latent_scale=1.0):
        # Undo the latent scale before decoding to RGB.
        return self.decoder(z / latent_scale)

    def reconstruct(self, images):
        # Decode the posterior mean for deterministic reconstruction.
        return self.decoder(self.encode(images)[0])

    def forward(self, images):
        # Decode a posterior sample and return mu and logvar for the KL loss.
        mu, logvar = self.encode(images)
        z = _sample_posterior(mu, logvar)
        return self.decoder(z), mu, logvar, z


class PatchDiscriminator(nn.Module):
    def __init__(self, width=64):
        super().__init__()
        self._config = {"width": width}
        # Shapes use width=64 and (B, 3, 128, 128) input. The three stride-2
        # convolutions increase channels and halve each spatial dimension.
        self.net = nn.Sequential(
            nn.Conv2d(3, width, 4, 2, 1),  # (B, 64, 64, 64)
            nn.LeakyReLU(0.2),
            nn.Conv2d(width, 2 * width, 4, 2, 1),  # (B, 128, 32, 32)
            nn.LeakyReLU(0.2),
            nn.Conv2d(2 * width, 4 * width, 4, 2, 1),  # (B, 256, 16, 16)
            nn.LeakyReLU(0.2),
            # The stride-1 head predicts a real/fake logit for each local patch.
            nn.Conv2d(4 * width, 1, 3, padding=1),  # (B, 1, 16, 16)
        )

    def config(self):
        # Return a copy of the width setting for checkpoint metadata.
        return dict(self._config)

    def forward(self, x):
        # Score a batch of real or reconstructed RGB images.
        return self.net(x)


class PerceptualLoss(nn.Module):
    """Learned LPIPS; frozen weights, but gradients still reach the reconstruction."""

    def __init__(self):
        super().__init__()
        import lpips

        # LPIPS 0.1.4 still calls torchvision's vgg16(pretrained=True) internally.
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message=(
                    r"The parameter 'pretrained' is deprecated|"
                    r"Arguments other than a weight enum or `None` for 'weights' are deprecated"
                ),
                category=UserWarning,
                module=r"torchvision\.models\._utils$",
            )
            self.metric = lpips.LPIPS(net="vgg", verbose=False)
        self.metric.eval().requires_grad_(False)

    def forward(self, prediction, target):
        # Cast prediction (reconstruction) and target (input) to float32.
        # Both are RGB batches (B, 3, H, W) in [-1, 1].
        # LPIPS pools weighted squared differences of normalized VGG features
        # to one distance per image pair (B, 1, 1, 1).
        # flatten(1) gives (B, 1). mean(1) returns (B,) for the caller to average.
        return self.metric(prediction.float(), target.float()).flatten(1).mean(1)


@torch.no_grad()
def calibrate_latent_scale(model, loader, device):
    """Calibrate the global latent scale using E[z²] = mu² + variance."""
    # Accumulate across batches in float64.
    total = torch.zeros((), dtype=torch.float64, device=device)
    count = 0
    for images, _ in loader:
        mu, logvar = model.encode(images.to(device))
        # Sum the posterior second moment over channels and spatial positions.
        total += (mu.double().square() + logvar.double().exp()).sum()
        count += mu.numel()

    # Divide by the total number of latent elements and take the reciprocal RMS.
    # This makes the expected mean square of the scaled latents equal to one.
    scale = (total / count).rsqrt().item()
    return scale
