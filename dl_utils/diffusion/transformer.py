"""Patch transformer with adaLN-Zero conditioning for DiT and SiT."""

import math

import torch
from torch import nn

from dl_utils.diffusion.data import NUM_CLASSES


def _frequencies(count, device=None):
    return torch.exp(-math.log(10000) * torch.arange(count, device=device) / count)


class TransformerTimeEmbedding(nn.Module):
    """Cosine then sine features for DiT timesteps and scaled SiT times."""

    frequencies: torch.Tensor

    def __init__(self, dim):
        super().__init__()
        self.register_buffer("frequencies", _frequencies(dim // 2))

    def forward(self, time):
        angles = time.reshape(-1, 1).float() * self.frequencies
        return torch.cat((angles.cos(), angles.sin()), dim=-1)


def position_embedding(height, width, dim, device):
    y, x = torch.meshgrid(
        torch.arange(height, device=device),
        torch.arange(width, device=device),
        indexing="ij",
    )
    frequencies = _frequencies(dim // 4, device)
    angles = [coordinate.flatten()[:, None] * frequencies for coordinate in (y, x)]
    return torch.cat([a.sin() for a in angles] + [a.cos() for a in angles], dim=-1)


def unpatchify(tokens, height, width, patch_size, channels):
    return (
        tokens.reshape(len(tokens), height, width, patch_size, patch_size, channels)
        .permute(0, 5, 1, 3, 2, 4)
        .reshape(len(tokens), channels, height * patch_size, width * patch_size)
    )


class Attention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, tokens):
        batch, length, dim = tokens.shape
        query, key, value = (
            self.qkv(tokens)
            .reshape(batch, length, 3, self.heads, dim // self.heads)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        weights = (
            query @ key.transpose(-1, -2) / math.sqrt(dim // self.heads)
        ).softmax(-1)
        output = (weights @ value).transpose(1, 2).reshape(batch, length, dim)
        return self.proj(output)


class DiTBlock(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False)
        self.attention = Attention(dim, heads)
        self.mlp = nn.Sequential(
            nn.Linear(dim, 4 * dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(4 * dim, dim),
        )
        modulation = nn.Linear(dim, 6 * dim)
        self.modulation = nn.Sequential(nn.SiLU(), modulation)
        nn.init.zeros_(modulation.weight)
        nn.init.zeros_(modulation.bias)

    def forward(self, tokens, condition):
        bias1, scale1, gate1, bias2, scale2, gate2 = self.modulation(condition)[
            :, None
        ].chunk(6, -1)
        tokens = tokens + gate1 * self.attention(
            self.norm1(tokens) * (1 + scale1) + bias1
        )
        return tokens + gate2 * self.mlp(self.norm2(tokens) * (1 + scale2) + bias2)


class DiffusionTransformer(nn.Module):
    def __init__(
        self,
        image_size=16,
        in_channels=4,
        out_channels=4,
        dim=384,
        depth=12,
        heads=6,
        patch_size=2,
        num_classes: int = NUM_CLASSES,
    ):
        super().__init__()
        self._config = {
            "image_size": image_size,
            "in_channels": in_channels,
            "out_channels": out_channels,
            "dim": dim,
            "depth": depth,
            "heads": heads,
            "patch_size": patch_size,
            "num_classes": num_classes,
        }
        self.sample_size, self.in_channels, self.out_channels = (
            image_size,
            in_channels,
            out_channels,
        )
        self.patch_size, self.dim, self.num_classes = patch_size, dim, num_classes
        self.patch = nn.Conv2d(in_channels, dim, patch_size, patch_size)
        self.time = nn.Sequential(
            TransformerTimeEmbedding(dim),
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )
        # The extra entry at index num_classes represents the null condition.
        self.classes = nn.Embedding(num_classes + 1, dim)
        self.blocks = nn.ModuleList([DiTBlock(dim, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim, elementwise_affine=False)
        modulation = nn.Linear(dim, 2 * dim)
        self.final_modulation = nn.Sequential(nn.SiLU(), modulation)
        self.output = nn.Linear(dim, patch_size**2 * out_channels)
        for layer in (modulation, self.output):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def config(self):
        return self._config

    def load_state_dict(self, state_dict, *args, **kwargs):
        """Restore the time features used by both training and EMA checkpoints."""
        if "time.0.frequencies" in state_dict:
            if not isinstance(self.time[0], TransformerTimeEmbedding):
                self.time[0] = TransformerTimeEmbedding(self.dim).to(self.patch.weight)
        elif "time.1.weight" in state_dict:
            # Earlier checkpoints used the U-Net's sine-first time encoding.
            from dl_utils.diffusion.unet import SinusoidalTimeEmbedding

            self.time[0] = SinusoidalTimeEmbedding(self.dim)
        return super().load_state_dict(state_dict, *args, **kwargs)

    def forward(self, images, time, labels=None):
        patches = self.patch(images)
        height, width = patches.shape[-2:]
        tokens = patches.flatten(2).transpose(1, 2)
        tokens = tokens + position_embedding(height, width, self.dim, images.device)
        if labels is None:
            labels = torch.full(
                (len(images),), self.num_classes, device=images.device, dtype=torch.long
            )
        condition = self.time(time) + self.classes(labels)
        for block in self.blocks:
            tokens = block(tokens, condition)
        bias, scale = self.final_modulation(condition)[:, None].chunk(2, -1)
        tokens = self.output(self.norm(tokens) * (1 + scale) + bias)
        return unpatchify(tokens, height, width, self.patch_size, self.out_channels)
