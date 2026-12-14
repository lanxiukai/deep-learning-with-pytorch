"""Compact time-conditioned U-Net shared by diffusion and flow lessons.

Adapted from the DGAI U-Net helper, with residual time conditioning and
spatial attention at selected resolutions. The default 128x128 model uses
attention at the 16x16 bottleneck.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn

# Shared time conditioning and residual primitives.


def group_count(channels: int, preferred: int = 8) -> int:
    groups = min(preferred, channels)
    while channels % groups != 0:
        groups -= 1
    return groups


class SinusoidalTimeEmbedding(nn.Module):
    """Fourier features for either integer diffusion steps or continuous time."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, time_steps: Tensor) -> Tensor:
        # time_steps shape: (B,) or (B, 1)
        time_steps = time_steps.reshape(-1).float()  # (B,)
        half = self.dim // 2
        frequencies = torch.exp(
            -math.log(10_000.0)
            * torch.arange(half, device=time_steps.device, dtype=time_steps.dtype)
            / (half - 1)
        )  # (half,)
        angles = time_steps[:, None] * frequencies[None, :]  # (B, half)
        return torch.cat((angles.sin(), angles.cos()), dim=-1)  # gamma_t (B, dim)


class TimeEmbedding(nn.Sequential):
    """Project sinusoidal time features into the U-Net's conditioning width."""

    def __init__(self, dim):
        # time_steps (B,) or (B, 1) -> time_embedding (e_t) (B, 4 * dim)
        super().__init__(
            SinusoidalTimeEmbedding(dim),
            nn.Linear(dim, 4 * dim),
            nn.SiLU(),
            nn.Linear(4 * dim, 4 * dim),
        )


class TimeResidualBlock(nn.Module):
    """Residual image block: inputs [B,C,H,W], time_embedding [B,D].

    Project the time vector into channels and broadcast it over spatial axes.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        time_dim: int,
    ) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(group_count(in_channels), in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.time_projection = nn.Sequential(
            nn.SiLU(), nn.Linear(time_dim, out_channels)
        )  # e_t (B, time_dim) -> (B, C_out)
        self.norm2 = nn.GroupNorm(group_count(out_channels), out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.skip = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv2d(in_channels, out_channels, 1)
        )

    def forward(self, inputs: Tensor, time_embedding: Tensor) -> Tensor:
        # inputs: (B, C_in, R, R), time_embedding (e_t): (B, time_dim)
        hidden = self.conv1(F.silu(self.norm1(inputs)))  # (B, C_out, R, R)
        hidden = hidden + self.time_projection(time_embedding)[:, :, None, None]
        hidden = self.conv2(F.silu(self.norm2(hidden)))  # (B, C_out, R, R)
        return hidden + self.skip(inputs)  # (B, C_out, R, R)


# U-Net stages and complete encoder-decoder.


class SelfAttention2d(nn.Module):
    """Spatial self-attention used only at explicitly selected resolutions."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.num_heads = 4
        self.head_dim = channels // self.num_heads
        self.scale = self.head_dim**-0.5
        self.norm = nn.GroupNorm(group_count(channels), channels)
        self.to_qkv = nn.Conv2d(channels, channels * 3, 1, bias=False)
        self.projection = nn.Conv2d(channels, channels, 1)

    def forward(self, inputs: Tensor) -> Tensor:
        # inputs: (B, C, R, R)
        batch, channels, height, width = inputs.shape
        qkv = self.to_qkv(self.norm(inputs)).reshape(
            batch, 3, self.num_heads, self.head_dim, height * width
        )  # (B, 3C, R, R) -> (B, 3, n_h, d_h, R*R)
        query, key, value = qkv.unbind(dim=1)  # Q, K, V: (B, n_h, d_h, n), n = R*R
        attention = (query.transpose(-2, -1) @ key) * self.scale  # (B, n_h, n, n)
        attention = attention.softmax(dim=-1)
        attended = value @ attention.transpose(-2, -1)  # (B, n_h, d_h, n)
        attended = attended.reshape(batch, channels, height, width)
        return inputs + self.projection(attended)  # (B, C, R, R)


class SpatialTransformer(nn.Module):
    """Apply self-attention, class cross-attention, and a feed-forward layer."""

    def __init__(self, channels: int, context_dim: int) -> None:
        super().__init__()
        # Normalize the image features and project channels before tokenization.
        self.input_projection = nn.Sequential(
            nn.GroupNorm(group_count(channels), channels),
            nn.Conv2d(channels, channels, 1),
        )
        # Group each attention module with the LayerNorm applied to its queries.
        self.self_attention = nn.ModuleList(
            [nn.LayerNorm(channels), nn.MultiheadAttention(channels, 4, batch_first=True)]
        )
        self.cross_attention = nn.ModuleList(
            [
                nn.LayerNorm(channels),
                nn.MultiheadAttention(
                    channels, 4, kdim=context_dim, vdim=context_dim, batch_first=True
                ),
            ]
        )
        # The same C -> 4*C -> C MLP runs independently on each spatial token.
        self.feed_forward = nn.Sequential(
            nn.LayerNorm(channels),
            nn.Linear(channels, 4 * channels),
            nn.GELU(),
            nn.Linear(4 * channels, channels),
        )
        self.output_projection = nn.Conv2d(channels, channels, 1)

    def forward(self, inputs: Tensor, class_tokens: Tensor) -> Tensor:
        # inputs are (B, C, H, W) and class_tokens are (B, N, context_dim).
        # Default LDM takes (B, 384, 2, 2) features and (B, 1, 256) class tokens.
        hidden = self.input_projection(inputs)
        # Flatten to (B, H*W, C), with H*W tokens, one per spatial position.
        # Each token has C channel features. Default LDM gives (B, 4, 384).
        tokens = hidden.flatten(2).transpose(1, 2)

        # Self-attention uses normalized spatial tokens for queries, keys, and
        # values. Each token sublayer adds its update to the incoming tokens.
        norm, attention = self.self_attention
        normalized = norm(tokens)
        attended, _ = attention(normalized, normalized, normalized, need_weights=False)
        tokens = tokens + attended

        # Spatial tokens supply queries. Class tokens supply keys and values.
        # A single class token gets attention weight 1 for every query.
        norm, attention = self.cross_attention
        conditioned, _ = attention(
            norm(tokens), class_tokens, class_tokens, need_weights=False
        )
        tokens = tokens + conditioned
        tokens = tokens + self.feed_forward(tokens)
        # Restore (B, C, H, W) and add the projected update to the input map.
        hidden = tokens.transpose(1, 2).reshape_as(inputs)
        return inputs + self.output_projection(hidden)


class UNetBlock(nn.Module):
    """Two time-conditioned residual blocks, followed by optional attention."""

    def __init__(self, in_channels, channels, time_dim, *, attention=False):
        super().__init__()
        self.block1 = TimeResidualBlock(in_channels, channels, time_dim)
        self.block2 = TimeResidualBlock(channels, channels, time_dim)
        self.attention = SelfAttention2d(channels) if attention else nn.Identity()

    def forward(self, inputs, time_embedding):
        # inputs: (B, C_in, R, R), time_embedding (e_t): (B, time_dim)
        inputs = self.block1(inputs, time_embedding)
        inputs = self.block2(inputs, time_embedding)
        return self.attention(inputs)  # (B, C_out, R, R)


class Resample(nn.Module):
    """Preserve resolution at endpoints or change it between U-Net levels."""

    def __init__(self, in_channels, out_channels, *, direction=None):
        super().__init__()
        if direction == "up":
            self.operation = nn.Sequential(
                nn.Upsample(scale_factor=2.0, mode="nearest"),
                nn.Conv2d(in_channels, out_channels, 3, padding=1),
            )
        elif direction == "down":
            self.operation = nn.Conv2d(
                in_channels, out_channels, 4, stride=2, padding=1
            )
        else:
            self.operation = nn.Identity()

    def forward(self, inputs):
        return self.operation(inputs)


class TimeConditionedUNet(nn.Module):
    """U-Net conditioned on time or noise level, with optional class conditioning.

    Multiple U-Net lessons share this interface; num_classes=None disables class conditioning.
    A class-conditional network reserves one embedding for labels=None (CFG).
    The additive mode conditions the time residual blocks. The cross-attention
    mode sends a class token to the bottleneck spatial Transformer.
    Spatial self-attention uses four heads.
    attention_levels selects encoder/decoder levels; the middle always has attention.
    output_norm_groups optionally overrides only the final GroupNorm.
    """

    def __init__(
        self,
        image_size: int = 128,
        in_channels: int = 3,
        hidden_dims: Sequence[int] = (64, 128, 256, 384),
        attention_levels: Sequence[int] | None = None,
        num_classes: int | None = None,
        out_channels: int | None = None,
        class_conditioning: str = "additive",
        output_norm_groups: int | None = None,
    ) -> None:
        super().__init__()
        # Shared core: image geometry, feature widths and attention placement.
        self.sample_size = image_size
        self.in_channels = in_channels
        self.out_channels = in_channels if out_channels is None else out_channels
        self.hidden_dims = tuple(hidden_dims)
        self.attention_levels = (
            (len(hidden_dims) - 1,)
            if attention_levels is None
            else tuple(attention_levels)
        )
        base_channels = hidden_dims[0]
        time_dim = 4 * base_channels

        # Shared core: embed the time or noise level, even without class labels.
        self.time_embedding = TimeEmbedding(base_channels)

        # Optional: skip these settings for unconditional DDPM/DDIM.
        self.num_classes = num_classes
        self.class_conditioning = class_conditioning
        self.output_norm_groups = output_norm_groups

        # Optional conditions: skip this group for unconditional DDPM/DDIM.
        # Category embedding: labels=None uses the extra entry at index num_classes.
        self.class_embedding = (
            nn.Embedding(num_classes + 1, time_dim) if num_classes is not None else None
        )

        # Shared core: input, encoder, middle, decoder and output projections.
        self.input_projection = nn.Conv2d(in_channels, base_channels, 3, padding=1)

        self._build_encoder(time_dim)
        self._build_middle(time_dim)
        self._build_decoder(time_dim)

        self.output_norm = nn.GroupNorm(
            group_count(base_channels)
            if output_norm_groups is None
            else output_norm_groups,
            base_channels,
        )
        self.output_projection = nn.Conv2d(
            base_channels, self.out_channels, 3, padding=1
        )

    def _build_encoder(self, time_dim):
        # Shared core: one block and one resampling operation per level.
        self.encoder, self.downsample = nn.ModuleList(), nn.ModuleList()
        for level, channels in enumerate(self.hidden_dims):
            has_next = level + 1 < len(self.hidden_dims)
            self.encoder.append(
                UNetBlock(
                    channels,
                    channels,
                    time_dim,
                    attention=level in self.attention_levels,
                )
            )  # (B, C[level], R, R) -> (B, C[level], R, R)
            self.downsample.append(
                Resample(
                    channels,
                    self.hidden_dims[level + 1] if has_next else channels,
                    direction="down" if has_next else None,
                )
            )  # (B, C[level], R, R) -> (B, C[level+1], R/2, R/2) if has_next
            # else (B, C[level], R, R)

    def _build_middle(self, time_dim):
        # Shared core: preserve resolution; middle attention is always enabled.
        # (B, C, R, R) -> (B, C, R, R)
        bottleneck_channels = self.hidden_dims[-1]
        self.middle_block1 = TimeResidualBlock(
            bottleneck_channels,
            bottleneck_channels,
            time_dim,
        )
        if (
            self.class_conditioning == "cross_attention"
            and self.class_embedding is not None
        ):
            self.middle_attention = SpatialTransformer(bottleneck_channels, time_dim)
        else:
            self.middle_attention = SelfAttention2d(bottleneck_channels)
        self.middle_block2 = TimeResidualBlock(
            bottleneck_channels,
            bottleneck_channels,
            time_dim,
        )

    def _build_decoder(self, time_dim):
        # Shared core: traverse levels in reverse and merge encoder skips.
        self.decoder, self.upsample = nn.ModuleList(), nn.ModuleList()
        for level in reversed(range(len(self.hidden_dims))):
            channels = self.hidden_dims[level]
            has_next = level > 0
            self.decoder.append(
                UNetBlock(
                    2 * channels,
                    channels,
                    time_dim,
                    attention=level in self.attention_levels,
                )
            )  # decoder_input[level] = cat(up[level + 1], skip[level])
            # Here up[len(hidden_dims)] denotes the middle output.
            # (B, 2*C[level], R, R) -> (B, C[level], R, R)
            self.upsample.append(
                Resample(
                    channels,
                    self.hidden_dims[level - 1] if has_next else channels,
                    direction="up" if has_next else None,
                )
            )  # (B, C[level], R, R) -> (B, C[level-1], 2R, 2R) if has_next
            # else (B, C[level], R, R)

    def config(self) -> dict[str, object]:
        """Record architecture and condition settings for model reconstruction."""
        config: dict[str, object] = {
            "image_size": self.sample_size,
            "in_channels": self.in_channels,
            "out_channels": self.out_channels,
            "hidden_dims": list(self.hidden_dims),
            "attention_levels": list(self.attention_levels),
            "num_classes": self.num_classes,
            "class_conditioning": self.class_conditioning,
        }
        if self.output_norm_groups is not None:
            config["output_norm_groups"] = self.output_norm_groups
        return config

    def _embed_conditions(self, images, time_steps, labels):
        """Return the residual blocks' time vector and optional class tokens."""
        time_embedding = self.time_embedding(time_steps)
        if self.class_embedding is None:
            return time_embedding, None
        if labels is None:
            assert self.num_classes is not None
            labels = torch.full(
                (len(images),), self.num_classes, device=images.device, dtype=torch.long
            )
        class_embedding = self.class_embedding(labels)
        if self.class_conditioning == "cross_attention":
            return time_embedding, class_embedding[:, None, :]  # (B, 1, time_dim)
        return time_embedding + class_embedding, None

    def forward(
        self,
        noisy_images: Tensor,
        time_steps: Tensor,
        labels: Tensor | None = None,
    ) -> Tensor:
        # noisy_images: (B, C_in, H, W), time_steps: (B,) or (B, 1)
        # Shared core 1: prepare the time embedding and any enabled optional conditions.
        time_embedding, class_tokens = self._embed_conditions(
            noisy_images, time_steps, labels
        )

        # Shared core 2: encode and retain skips before resampling.
        hidden = self.input_projection(noisy_images)  # (B, C, H, W)
        skips = []
        for block, down in zip(self.encoder, self.downsample):
            hidden = block(hidden, time_embedding)
            skips.append(hidden)
            hidden = down(hidden)

        # Shared core 3: process the lowest-resolution features.
        hidden = self.middle_block1(hidden, time_embedding)
        if class_tokens is None:
            hidden = self.middle_attention(hidden)
        else:
            hidden = self.middle_attention(hidden, class_tokens)
        hidden = self.middle_block2(hidden, time_embedding)

        # Shared core 4: decode with skips from low to high resolution.
        for block, up in zip(self.decoder, self.upsample):
            hidden = block(torch.cat((hidden, skips.pop()), dim=1), time_embedding)
            hidden = up(hidden)

        # Shared core 5: project to prediction channels.
        return self.output_projection(F.silu(self.output_norm(hidden)))
