"""Shared scalar-time embeddings and time-conditioned convolutional residual blocks."""

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn


def group_count(channels: int, preferred: int = 8) -> int:
    groups = min(preferred, channels)
    while channels % groups != 0:
        groups -= 1
    return groups


class SinusoidalTimeEmbedding(nn.Module):
    """Fourier features for either integer diffusion steps or continuous time."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        if dim < 4 or dim % 2:
            raise ValueError("Time embedding dimension must be even and at least 4.")
        self.dim = dim

    def forward(self, time: Tensor) -> Tensor:
        time = time.reshape(-1).float()
        half = self.dim // 2
        frequencies = torch.exp(
            -math.log(10_000.0)
            * torch.arange(half, device=time.device, dtype=time.dtype)
            / (half - 1)
        )
        angles = time[:, None] * frequencies[None, :]
        return torch.cat((angles.sin(), angles.cos()), dim=-1)


class TimeEmbedding(nn.Sequential):
    """Project sinusoidal time features into the U-Net's conditioning width."""

    def __init__(self, dim):
        super().__init__(
            SinusoidalTimeEmbedding(dim),
            nn.Linear(dim, 4 * dim),
            nn.SiLU(),
            nn.Linear(4 * dim, 4 * dim),
        )


class ResidualBlock(nn.Module):
    """Residual image block: inputs [B,C,H,W], time_embedding [B,D].

    Project the time vector into channels and broadcast it over spatial axes.
    output_scale applies to the complete residual sum (SR3 uses 1/sqrt(2)).
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        time_dim: int,
        output_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.output_scale = output_scale
        self.norm1 = nn.GroupNorm(group_count(in_channels), in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.time_projection = nn.Sequential(
            nn.SiLU(), nn.Linear(time_dim, out_channels)
        )
        self.norm2 = nn.GroupNorm(group_count(out_channels), out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.skip = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv2d(in_channels, out_channels, 1)
        )

    def forward(self, inputs: Tensor, time_embedding: Tensor) -> Tensor:
        hidden = self.conv1(F.silu(self.norm1(inputs)))
        hidden = hidden + self.time_projection(time_embedding)[:, :, None, None]
        hidden = self.conv2(F.silu(self.norm2(hidden)))
        return (hidden + self.skip(inputs)) * self.output_scale
