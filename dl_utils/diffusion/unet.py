"""Compact time-conditioned U-Net shared by diffusion and flow lessons.

The architecture descends from the DGAI chapter helper originally bundled with
this repository.  It keeps residual time conditioning and spatial attention,
and places attention at declared low-resolution levels. The default 128x128
model uses attention at the 16x16 bottleneck.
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
        if dim < 4 or dim % 2:
            raise ValueError("Time embedding dimension must be even and at least 4.")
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
        return (hidden + self.skip(inputs)) * self.output_scale  # (B, C_out, R, R)


# U-Net stages and complete encoder-decoder.


class SelfAttention2d(nn.Module):
    """Spatial self-attention used only at explicitly selected resolutions."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.num_heads = 4
        if channels % self.num_heads:
            raise ValueError("Attention channels must be divisible by four heads.")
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


class UNetBlock(nn.Module):
    """Two time-conditioned residual blocks, followed by optional attention."""

    def __init__(self, in_channels, channels, time_dim, *, attention=False, scale=1.0):
        super().__init__()
        self.block1 = TimeResidualBlock(
            in_channels, channels, time_dim, output_scale=scale
        )
        self.block2 = TimeResidualBlock(
            channels, channels, time_dim, output_scale=scale
        )
        self.attention = SelfAttention2d(channels) if attention else nn.Identity()

    def forward(self, inputs, time_embedding):
        # inputs: (B, C_in, R, R), time_embedding (e_t): (B, time_dim)
        inputs = self.block1(inputs, time_embedding)
        inputs = self.block2(inputs, time_embedding)
        return self.attention(inputs)  # (B, C_out, R, R)


class Resample(nn.Module):
    """Change resolution with ordinary convolutions or SR3 residual branches."""

    def __init__(
        self, in_channels, out_channels, time_dim, *, direction=None, residual=False
    ):
        super().__init__()
        # Shared core: select the direction; endpoints preserve resolution.
        if direction not in (None, "up", "down"):
            raise ValueError("Resampling direction must be up, down, or None.")
        self.up = direction == "up"
        self.residual = residual and (direction is not None)

        # Shared core: identity or ordinary up/downsampling (self.residual=False).
        if not self.residual:  # residual == False
            if direction is None:
                self.operation = nn.Identity()
            elif self.up:  # direction == "up"
                self.operation = nn.Sequential(
                    nn.Upsample(scale_factor=2.0, mode="nearest"),
                    nn.Conv2d(in_channels, out_channels, 3, padding=1),
                )  # (B, C_in, R, R) -> (B, C_out, 2R, 2R)
            else:  # direction == "down"
                self.operation = nn.Conv2d(
                    in_channels, out_channels, 4, stride=2, padding=1
                )  # (B, C_in, R, R) -> (B, C_out, R/2, R/2)
        else:  # direction is not None, residual == True
            # Optional: SR3 residual resampling; skip for unconditional DDPM/DDIM.
            self.norm = nn.GroupNorm(group_count(in_channels), in_channels)
            self.main = nn.Conv2d(in_channels, out_channels, 3, padding=1)
            self.time_projection = nn.Linear(time_dim, out_channels)
            self.last = nn.Conv2d(out_channels, out_channels, 3, padding=1)
            self.skip = nn.Conv2d(in_channels, out_channels, 1)

    def forward(self, inputs, time_embedding):
        # inputs: (B, C_in, R, R), time_embedding (e_t): (B, time_dim)
        # Shared core: identity or ordinary resampling without time conditioning.
        if not self.residual:
            return self.operation(inputs)

        # Optional: SR3 residual resampling uses the time embedding.

        def _resize(y):
            return (
                F.interpolate(y, scale_factor=2, mode="nearest")
                if self.up
                else F.avg_pool2d(y, 2)
            )  # (B, C_in, 2R, 2R) if self.up else (B, C_in, R/2, R/2)

        hidden = self.main(_resize(F.silu(self.norm(inputs))))
        hidden = self.last(
            F.silu(hidden + self.time_projection(time_embedding)[:, :, None, None])
        )  # (B, C_out, R_sample, R_sample)
        return (hidden + self.skip(_resize(inputs))) / math.sqrt(2)


class TimeConditionedUNet(nn.Module):
    """U-Net conditioned on time or noise level, with optional class conditioning.

    Multiple U-Net lessons share this interface; num_classes=None disables class conditioning.
    A class-conditional network reserves one embedding for labels=None (CFG).
    Attention uses four heads; residual blocks use no dropout.
    attention_levels selects encoder/decoder levels; the middle always has attention.
    output_norm_groups optionally overrides only the final GroupNorm.
    extra_time supplies the auxiliary noise-level condition used by CDM.

    Reading guide: "Shared core" sections apply to every TimeConditionedUNet configuration.
    "Optional" sections can be skipped when learning unconditional DDPM/DDIM
    with default settings.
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
        residual_resampling: bool = False,
        extra_noise_condition: bool = False,
        residual_scale: float = 1.0,
        output_norm_groups: int | None = None,
    ) -> None:
        super().__init__()
        # Optional: validate class conditioning; skip for unconditional DDPM/DDIM.
        if class_conditioning not in ("additive", "cross_attention"):
            raise ValueError("class_conditioning must be additive or cross_attention.")

        # Shared core: validate channel widths, image size and attention levels.
        if not hidden_dims or any(channels < 1 for channels in hidden_dims):
            raise ValueError("hidden_dims must contain positive channel counts.")
        if image_size < 2 ** (len(hidden_dims) - 1) or image_size % 2 ** (
            len(hidden_dims) - 1
        ):
            raise ValueError(
                "image_size must be divisible by the U-Net downsampling factor."
            )
        if attention_levels is not None and any(
            level not in range(len(hidden_dims)) for level in attention_levels
        ):
            raise ValueError("attention_levels must index an encoder/decoder level.")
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
        if output_norm_groups is not None and (
            not isinstance(output_norm_groups, int)
            or isinstance(output_norm_groups, bool)
            or output_norm_groups < 1
            or base_channels % output_norm_groups
        ):
            raise ValueError(
                "output_norm_groups must be a positive integer dividing the base channels."
            )
        time_dim = 4 * base_channels

        # Shared core: embed the time or noise level, even without class labels.
        self.time_embedding = TimeEmbedding(base_channels)

        # Optional: skip these settings for unconditional DDPM/DDIM.
        # Defaults: no class/extra-noise condition, ordinary resampling, scale 1.
        self.num_classes = num_classes
        self.class_conditioning = class_conditioning
        self.residual_resampling = residual_resampling
        self.extra_noise_condition = extra_noise_condition
        self.residual_scale = residual_scale
        self.output_norm_groups = output_norm_groups

        # Optional conditions: skip this group for unconditional DDPM/DDIM.
        # Category embedding: labels=None uses the extra entry at index num_classes.
        self.class_embedding = (
            nn.Embedding(num_classes + 1, time_dim) if num_classes is not None else None
        )

        # CDM condition augmentation: embed the auxiliary noise level.
        self.aux_time_embedding = (
            TimeEmbedding(base_channels) if extra_noise_condition else None
        )

        # One-token category condition at the bottleneck.
        bottleneck_channels = hidden_dims[-1]
        self.class_cross_attention = (
            SingleTokenClassConditioning(bottleneck_channels, time_dim)
            if class_conditioning == "cross_attention" and num_classes is not None
            else None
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
        # For unconditional DDPM/DDIM, scale=1 and residual=False.
        self.encoder, self.downsample = nn.ModuleList(), nn.ModuleList()
        for level, channels in enumerate(self.hidden_dims):
            has_next = level + 1 < len(self.hidden_dims)
            self.encoder.append(
                UNetBlock(
                    channels,
                    channels,
                    time_dim,
                    attention=level in self.attention_levels,
                    scale=self.residual_scale,
                )
            )  # (B, C[level], R, R) -> (B, C[level], R, R)
            self.downsample.append(
                Resample(
                    channels,
                    self.hidden_dims[level + 1] if has_next else channels,
                    time_dim,
                    direction="down" if has_next else None,
                    residual=self.residual_resampling,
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
            output_scale=self.residual_scale,
        )
        self.middle_attention = SelfAttention2d(bottleneck_channels)
        self.middle_block2 = TimeResidualBlock(
            bottleneck_channels,
            bottleneck_channels,
            time_dim,
            output_scale=self.residual_scale,
        )

    def _build_decoder(self, time_dim):
        # Shared core: traverse levels in reverse and merge encoder skips.
        # For unconditional DDPM/DDIM, scale=1 and residual=False.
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
                    scale=self.residual_scale,
                )
            )  # decoder_input[level] = cat(up[level + 1], skip[level])
            # Here up[len(hidden_dims)] denotes the middle output.
            # (B, 2*C[level], R, R) -> (B, C[level], R, R)
            self.upsample.append(
                Resample(
                    channels,
                    self.hidden_dims[level - 1] if has_next else channels,
                    time_dim,
                    direction="up" if has_next else None,
                    residual=self.residual_resampling,
                )
            )  # (B, C[level], R, R) -> (B, C[level-1], 2R, 2R) if has_next
            # else (B, C[level], R, R)

    def config(self) -> dict[str, object]:
        """Record architecture and condition settings for model reconstruction."""
        # Checkpoint bookkeeping: skip on the first architecture reading pass.
        config: dict[str, object] = {
            "image_size": self.sample_size,
            "in_channels": self.in_channels,
            "out_channels": self.out_channels,
            "hidden_dims": list(self.hidden_dims),
            "attention_levels": list(self.attention_levels),
            "num_classes": self.num_classes,
            "class_conditioning": self.class_conditioning,
            "residual_resampling": self.residual_resampling,
            "extra_noise_condition": self.extra_noise_condition,
            "residual_scale": self.residual_scale,
        }
        if self.output_norm_groups is not None:
            config["output_norm_groups"] = self.output_norm_groups
        return config

    def _embed_conditions(self, images, time_steps, labels, extra_time):
        """Build the shared time vector, then add enabled optional conditions."""
        # Shared core: embed the time or noise level as the condition vector.
        time_embedding = self.time_embedding(time_steps)
        context = None  # Remains None for unconditional DDPM/DDIM.

        # Optional: skip both condition branches for unconditional DDPM/DDIM.
        # Category condition: additive or retained as cross-attention context.
        if self.class_embedding is not None:
            assert self.num_classes is not None
            if labels is None:
                labels = torch.full(
                    (len(images),),
                    self.num_classes,
                    device=images.device,
                    dtype=torch.long,
                )  # (B,)
            context = self.class_embedding(labels)
            if self.class_conditioning == "additive":
                time_embedding = time_embedding + context

        # CDM condition-noise level: independent of the diffusion time.
        if self.aux_time_embedding is not None:
            if extra_time is None:
                raise ValueError(
                    "extra_time is required for auxiliary noise conditioning."
                )
            time_embedding = time_embedding + self.aux_time_embedding(extra_time)
        return time_embedding, context

    def forward(
        self,
        noisy_images: Tensor,
        time_steps: Tensor,
        labels: Tensor | None = None,
        *,
        extra_time=None,
        return_features=False,
    ) -> Tensor | tuple[Tensor, Tensor]:
        # noisy_images: (B, C_in, H, W), time_steps: (B,) or (B, 1)
        # Shared core 1: prepare the time embedding and any enabled optional conditions.
        time_embedding, class_context = self._embed_conditions(
            noisy_images, time_steps, labels, extra_time
        )

        # Shared core 2: encode and retain skips before resampling.
        hidden = self.input_projection(noisy_images)  # (B, C, H, W)
        skips = []
        for block, down in zip(self.encoder, self.downsample):
            hidden = block(hidden, time_embedding)
            skips.append(hidden)
            hidden = down(hidden, time_embedding)

        # Shared core 3: process the lowest-resolution features.
        hidden = self.middle_block1(hidden, time_embedding)
        hidden = self.middle_attention(hidden)
        hidden = self.middle_block2(hidden, time_embedding)

        # Optional: category context and features; skip for unconditional DDPM/DDIM.
        if self.class_cross_attention is not None:
            hidden = self.class_cross_attention(hidden, class_context)
        features = hidden.mean(dim=(-2, -1))

        # Shared core 4: decode with skips from low to high resolution.
        for block, up in zip(self.decoder, self.upsample):
            hidden = block(torch.cat((hidden, skips.pop()), dim=1), time_embedding)
            hidden = up(hidden, time_embedding)

        # Shared core 5: project to prediction channels; return output by default.
        output = self.output_projection(F.silu(self.output_norm(hidden)))
        # Optional: return pooled features as well when return_features=True.
        return (output, features) if return_features else output


# Optional category-conditioning module; skip for unconditional DDPM/DDIM.


class SingleTokenClassConditioning(nn.Module):
    """One semantic token: softmax is 1; the class value is broadcast spatially."""

    def __init__(self, channels, context_dim):
        super().__init__()
        self.norm = nn.LayerNorm(channels)
        self.context = nn.Linear(context_dim, channels)
        self.attention = nn.MultiheadAttention(channels, 4, batch_first=True)

    def forward(self, images, context):
        tokens = images.flatten(2).transpose(1, 2)
        context = self.context(context)[:, None]
        update, _ = self.attention(
            self.norm(tokens), context, context, need_weights=False
        )
        return images + update.transpose(1, 2).reshape_as(images)
