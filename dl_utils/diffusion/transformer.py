"""Patch transformer with adaLN-Zero conditioning for DiT and SiT."""

import math

import torch
from torch import nn

from dl_utils.diffusion.data import NUM_CLASSES


def _frequencies(count, device=None):
    # Fixed frequencies 10000 ** (-i / count) for i = 0, ..., count - 1.
    return torch.exp(-math.log(10000) * torch.arange(count, device=device) / count)


class TransformerTimeEmbedding(nn.Module):
    """Cosine then sine features for DiT timesteps and scaled SiT times."""

    frequencies: torch.Tensor

    def __init__(self, dim):
        super().__init__()
        # Save the fixed frequencies as a buffer so they follow the model's device.
        self.register_buffer("frequencies", _frequencies(dim // 2))

    def forward(self, time):
        # Multiply one time per sample by each frequency to get (B, dim // 2).
        # Concatenate all cosine features, then all sine features, to get (B, dim).
        angles = time.reshape(-1, 1).float() * self.frequencies
        return torch.cat((angles.cos(), angles.sin()), dim=-1)


def position_embedding(height, width, dim, device):
    # The row and column grids describe patch positions, each of shape (height, width).
    y, x = torch.meshgrid(
        torch.arange(height, device=device),
        torch.arange(width, device=device),
        indexing="ij",
    )
    # Flatten in row-major order to match the patch sequence. Each axis gets
    # dim // 4 frequencies. Pack the sine features for y and x, then the cosine
    # features for y and x, to get (height * width, dim).
    frequencies = _frequencies(dim // 4, device)
    angles = [coordinate.flatten()[:, None] * frequencies for coordinate in (y, x)]
    return torch.cat([a.sin() for a in angles] + [a.cos() for a in angles], dim=-1)


def unpatchify(tokens, height, width, patch_size, channels):
    # height and width count patches. Each output token stores a P x P patch
    # in (patch_row, patch_col, channel) order, where P is patch_size.
    # Reorder to (B, channels, height, P, width, P), then merge the two pairs
    # of spatial axes to rebuild (B, channels, height * P, width * P).
    return (
        tokens.reshape(len(tokens), height, width, patch_size, patch_size, channels)
        .permute(0, 5, 1, 3, 2, 4)
        .reshape(len(tokens), channels, height * patch_size, width * patch_size)
    )


class Attention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        # Pack the three learned projections into one linear layer.
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, tokens):
        # N patch tokens per sample, each with D features. All three projections
        # use the same tokens for self-attention and yield (B, heads, N, d_head).
        # d_head is D // heads.
        batch, length, dim = tokens.shape
        query, key, value = (
            self.qkv(tokens)
            .reshape(batch, length, 3, self.heads, dim // self.heads)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        # Scaled query-key scores have shape (B, heads, N, N). Softmax over
        # the key axis gives a distribution over patches for each query and head.
        weights = (
            query @ key.transpose(-1, -2) / math.sqrt(dim // self.heads)
        ).softmax(-1)
        # Mix the values within each head, then join the heads into (B, N, D).
        output = (weights @ value).transpose(1, 2).reshape(batch, length, dim)
        return self.proj(output)


class DiTBlock(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        # The condition supplies the affine parameters for both LayerNorms.
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False)
        self.attention = Attention(dim, heads)
        # Apply the same dim -> 4 * dim -> dim MLP independently to each token.
        self.mlp = nn.Sequential(
            nn.Linear(dim, 4 * dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(4 * dim, dim),
        )
        # Attention and MLP branches each get a bias, scale, and residual gate.
        # Both gates start at zero, so the block starts as the identity map.
        modulation = nn.Linear(dim, 6 * dim)
        self.modulation = nn.Sequential(nn.SiLU(), modulation)
        nn.init.zeros_(modulation.weight)
        nn.init.zeros_(modulation.bias)

    def forward(self, tokens, condition):
        # Split the (B, 6 * dim) projection into six (B, 1, dim) tensors.
        # The singleton axis broadcasts the per-sample parameters over all tokens.
        bias1, scale1, gate1, bias2, scale2, gate2 = self.modulation(condition)[
            :, None
        ].chunk(6, -1)
        # Modulate each normalized input by x * (1 + scale) + bias. Multiply
        # each branch output by its gate channel by channel and add it to the input.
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
        # Kernel size and stride both equal patch_size, so each patch is disjoint.
        self.patch = nn.Conv2d(in_channels, dim, patch_size, patch_size)
        # Project the fixed time encoding into the same feature space as the classes.
        self.time = nn.Sequential(
            TransformerTimeEmbedding(dim),
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )
        # The extra entry at index num_classes represents the null class for CFG.
        self.classes = nn.Embedding(num_classes + 1, dim)
        self.blocks = nn.ModuleList([DiTBlock(dim, heads) for _ in range(depth)])
        # Condition the final normalization with bias and scale, then predict a patch.
        self.norm = nn.LayerNorm(dim, elementwise_affine=False)
        modulation = nn.Linear(dim, 2 * dim)
        self.final_modulation = nn.Sequential(nn.SiLU(), modulation)
        self.output = nn.Linear(dim, patch_size**2 * out_channels)
        # Start with zero final bias, scale, and patch predictions.
        for layer in (modulation, self.output):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def config(self):
        # Checkpoints use these constructor arguments to rebuild the model.
        return self._config

    def load_state_dict(self, state_dict, *args, **kwargs):
        """Restore the time features used by both training and EMA checkpoints."""
        # The frequency buffer identifies the cosine-first encoding. When swapping
        # it back in, match the device and dtype of the live model.
        if "time.0.frequencies" in state_dict:
            if not isinstance(self.time[0], TransformerTimeEmbedding):
                self.time[0] = TransformerTimeEmbedding(self.dim).to(self.patch.weight)
        elif "time.1.weight" in state_dict:
            # Earlier checkpoints used the U-Net's sine-first time encoding.
            from dl_utils.diffusion.unet import SinusoidalTimeEmbedding

            self.time[0] = SinusoidalTimeEmbedding(self.dim)
        return super().load_state_dict(state_dict, *args, **kwargs)

    def forward(self, images, time, labels=None):
        # Each sample has one time and one optional class ID. Project the input
        # latents (B, C_in, H, W) to a patch grid (B, dim, H_p, W_p).
        patches = self.patch(images)
        height, width = patches.shape[-2:]
        # One token per patch, with dim features. The default 16 x 16 latent and
        # 2 x 2 patches give (B, 64, 384). Positions broadcast across the batch.
        tokens = patches.flatten(2).transpose(1, 2)
        tokens = tokens + position_embedding(height, width, self.dim, images.device)
        # Missing labels select the null class for every sample.
        if labels is None:
            labels = torch.full(
                (len(images),), self.num_classes, device=images.device, dtype=torch.long
            )
        # Sum time and class embeddings into one (B, dim) condition for all blocks.
        condition = self.time(time) + self.classes(labels)
        for block in self.blocks:
            tokens = block(tokens, condition)
        # Broadcast the final bias and scale over tokens, then predict the values
        # for each patch. With the default latents, unpatchify gives (B, 8, 16, 16)
        # for DiT noise and variance parameters, or (B, 4, 16, 16) for SiT velocity.
        bias, scale = self.final_modulation(condition)[:, None].chunk(2, -1)
        tokens = self.output(self.norm(tokens) * (1 + scale) + bias)
        return unpatchify(tokens, height, width, self.patch_size, self.out_channels)
