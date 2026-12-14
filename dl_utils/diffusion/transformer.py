"""Patch transformer with adaLN-Zero conditioning for DiT and SiT."""

import math

import torch
from torch import nn

from dl_utils.diffusion.data import NUM_CLASSES


def _frequencies(count, device=None):
    # Return a (count,) tensor with fixed frequencies 10000 ** (-i / count)
    # for i = 0, ..., count - 1.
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
    # Both coordinate grids have shape (height, width). With indexing="ij",
    # patch (i, j) has row x[i, j] = i and column y[i, j] = j.
    x, y = torch.meshgrid(
        torch.arange(height, device=device),
        torch.arange(width, device=device),
        indexing="ij",
    )
    # Row-major flattening puts patch (i, j) at index i * width + j, matching
    # the patch token sequence. Each axis gets dim // 4 frequencies.
    # Pack the sine features for x and y, then the cosine features for x and y,
    # to get (height * width, dim).
    frequencies = _frequencies(dim // 4, device)
    angles = [coordinate.flatten()[:, None] * frequencies for coordinate in (x, y)]
    return torch.cat([a.sin() for a in angles] + [a.cos() for a in angles], dim=-1)


def unpatchify(tokens, height, width, patch_size, channels):
    # H_p and W_p count patch rows and columns. P is patch_size and C is channels.
    # Reshape (B, H_p * W_p, P * P * C) to (B, H_p, W_p, P, P, C).
    # The last three axes give the row, column, and channel within each patch.
    # Permute to (B, C, H_p, P, W_p, P) to group grid and patch rows together
    # and grid and patch columns together. Merge each pair to get (B, C, H_p * P, W_p * P).
    # Local coordinates (u, v) in patch (i, j) map to (i * P + u, j * P + v).
    return (
        tokens.reshape(len(tokens), height, width, patch_size, patch_size, channels)
        .permute(0, 5, 1, 3, 2, 4)
        .reshape(len(tokens), channels, height * patch_size, width * patch_size)
    )


class DiTBlock(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        # The condition supplies the affine parameters for both LayerNorms.
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False)
        self.attention = nn.MultiheadAttention(dim, heads, batch_first=True)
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
        # tokens has shape (B, N, dim), with one token per patch.
        # Split the (B, 6 * dim) projection into six (B, 1, dim) tensors.
        # The singleton axis broadcasts the per-sample parameters over all tokens.
        bias1, scale1, gate1, bias2, scale2, gate2 = self.modulation(condition)[
            :, None
        ].chunk(6, -1)
        # Broadcast scale1 and bias1 (B, 1, dim) over normalized tokens (B, N, dim).
        # Use these modulated tokens for all three attention projections.
        modulated = self.norm1(tokens) * (1 + scale1) + bias1
        # The call returns attended tokens (B, N, dim) and None for the weights.
        attended, _ = self.attention(
            modulated, modulated, modulated, need_weights=False
        )
        # Broadcast gate1 (B, 1, dim) over N tokens and add the gated update.
        tokens = tokens + gate1 * attended
        # The MLP uses the updated tokens. Gate its (B, N, dim) output in the
        # same way before adding the second residual.
        return tokens + gate2 * self.mlp(self.norm2(tokens) * (1 + scale2) + bias2)


class DiffusionTransformer(nn.Module):
    def __init__(
        self,
        latent_size=16,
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
            "latent_size": latent_size,
            "in_channels": in_channels,
            "out_channels": out_channels,
            "dim": dim,
            "depth": depth,
            "heads": heads,
            "patch_size": patch_size,
            "num_classes": num_classes,
        }
        # Evaluation uses the latent grid side length to allocate its starting noise.
        self.sample_size, self.in_channels, self.out_channels = (
            latent_size,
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

    def forward(self, images, time, labels=None):
        # Each sample has one time and one optional class ID. Project the input
        # latents (B, C_in, H, W) to a patch grid (B, dim, H_p, W_p), where
        # P is patch_size, H_p = H // P, and W_p = W // P.
        patches = self.patch(images)
        height, width = patches.shape[-2:]
        # Flatten the grid to (B, H_p * W_p, dim), with one token per patch.
        # The position table (H_p * W_p, dim) broadcasts across the batch.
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
        # Map condition (B, dim) to (B, 2 * dim), then insert the token axis
        # to get (B, 1, 2 * dim). Split into bias and scale, each (B, 1, dim).
        bias, scale = self.final_modulation(condition)[:, None].chunk(2, -1)
        # Broadcast bias and scale over normalized tokens (B, H_p * W_p, dim).
        # Project the modulated tokens to (B, H_p * W_p, P * P * C_out).
        tokens = self.output(self.norm(tokens) * (1 + scale) + bias)
        # Rebuild (B, C_out, H_p * P, W_p * P). DiT predicts noise and variance
        # parameters, and SiT predicts velocity.
        return unpatchify(tokens, height, width, self.patch_size, self.out_channels)
