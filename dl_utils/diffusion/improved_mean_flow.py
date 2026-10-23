"""iMF condition tokens, auxiliary instantaneous velocity and stopped JVP."""

import itertools

import torch
from torch import nn

from dl_utils.diffusion.blocks import SinusoidalTimeEmbedding
from dl_utils.diffusion.data import NUM_CLASSES
from dl_utils.diffusion.transformer import Attention, position_embedding, unpatchify


class ContextBlock(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.attention = Attention(dim, heads)
        self.mlp = nn.Sequential(
            nn.Linear(dim, 4 * dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(4 * dim, dim),
        )
        self.gate1, self.gate2 = (
            nn.Parameter(torch.zeros(dim)),
            nn.Parameter(torch.zeros(dim)),
        )

    def forward(self, tokens):
        tokens = tokens + self.gate1 * self.attention(self.norm1(tokens))
        return tokens + self.gate2 * self.mlp(self.norm2(tokens))


class ImprovedMeanFlow(nn.Module):
    def __init__(
        self,
        image_size=16,
        in_channels=4,
        out_channels=4,
        dim=384,
        depth=12,
        heads=6,
        patch_size=2,
        num_classes=NUM_CLASSES,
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
        self.null_class = num_classes
        self.patch = nn.Conv2d(in_channels, dim, patch_size, patch_size)
        self.time = nn.Sequential(
            SinusoidalTimeEmbedding(dim),
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )
        self.classes = nn.Embedding(num_classes + 1, dim)
        self.slots = nn.Parameter(torch.randn(6, dim) * 0.02)
        self.blocks = nn.ModuleList([ContextBlock(dim, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim, elementwise_affine=False)
        self.output = nn.Linear(dim, patch_size**2 * out_channels)
        self.velocity_head = nn.Linear(dim, patch_size**2 * out_channels)
        for layer in (self.output, self.velocity_head):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def config(self):
        return self._config

    def forward(
        self,
        state,
        r,
        t,
        labels=None,
        omega=None,
        lower=None,
        upper=None,
        *,
        return_velocity=False,
    ):
        if labels is None:
            labels = torch.full(
                (len(state),), self.null_class, device=state.device, dtype=torch.long
            )
        omega = torch.ones_like(t) if omega is None else omega
        lower = torch.zeros_like(t) if lower is None else lower
        upper = torch.ones_like(t) if upper is None else upper
        conditions = (
            torch.stack(
                [
                    self.time(r * 1000),
                    self.time(t * 1000),
                    self.classes(labels),
                    self.time(omega.log() * 1000),
                    self.time(lower * 1000),
                    self.time(upper * 1000),
                ],
                1,
            )
            + self.slots
        )
        patches = self.patch(state)
        height, width = patches.shape[-2:]
        tokens = patches.flatten(2).transpose(1, 2) + position_embedding(
            height, width, self.dim, state.device
        )
        tokens = torch.cat((conditions, tokens), 1)
        for block in self.blocks:
            tokens = block(tokens)
        tokens = self.norm(tokens[:, 6:])
        mean = unpatchify(
            self.output(tokens), height, width, self.patch_size, self.out_channels
        )
        if return_velocity:
            velocity = unpatchify(
                self.velocity_head(tokens),
                height,
                width,
                self.patch_size,
                self.out_channels,
            )
            return mean, velocity
        return mean


def induced_velocity(model, state, r, t, labels, omega, lower, upper, velocity):
    mean, derivative = torch.func.jvp(
        lambda z, start, end: model(z, start, end, labels, omega, lower, upper),
        (state, r, t),
        (velocity.detach(), torch.zeros_like(r), torch.ones_like(t)),
    )
    # The JVP value is a target correction, not another gradient path.
    return mean + (t - r)[:, None, None, None] * derivative.detach()


def imf_loss(
    model,
    clean,
    labels,
    *,
    label_dropout=0.1,
    equal_time_probability=0.5,
    full_interval_probability=0.5,
    max_guidance=5.0,
    guidance_lower_max=0.3,
    guidance_upper_min=0.7,
    adaptive_epsilon=1e-3,
    auxiliary_weight=1.0,
    return_components=False,
):
    batch = len(clean)
    r, t = torch.randn(2, batch, device=clean.device).sigmoid().sort(0).values.unbind(0)
    r = torch.where(torch.rand_like(t) < equal_time_probability, t, r)
    noise = torch.randn_like(clean)
    state = (1 - t[:, None, None, None]) * clean + t[:, None, None, None] * noise
    target = noise - clean
    dropped = torch.rand_like(t) < label_dropout
    labels = torch.where(dropped, model.null_class, labels)
    omega = torch.where(dropped, 1, 1 + (max_guidance - 1) * torch.rand_like(t))
    lower, upper = (
        guidance_lower_max * torch.rand_like(t),
        guidance_upper_min + (1 - guidance_upper_min) * torch.rand_like(t),
    )
    full_interval = torch.rand_like(t) < full_interval_probability
    lower, upper = (
        torch.where(full_interval, 0, lower),
        torch.where(full_interval, 1, upper),
    )
    effective = torch.where((t >= lower) & (t <= upper), omega, 1)
    _, velocity = model(
        state, t, t, labels, effective, lower, upper, return_velocity=True
    )
    with torch.no_grad():
        _, unconditional = model(
            state, t, t, None, torch.ones_like(t), lower, upper, return_velocity=True
        )
        guided = target + (1 - 1 / effective)[:, None, None, None] * (
            velocity.detach() - unconditional
        )
        guided = torch.where(dropped[:, None, None, None], target, guided)
    induced = induced_velocity(
        model, state, r, t, labels, omega, lower, upper, velocity
    )
    main_error = (induced - guided).square().flatten(1).mean(1)
    auxiliary_error = (velocity - guided).square().flatten(1).mean(1)
    loss = (
        main_error / (main_error.detach() + adaptive_epsilon).sqrt()
        + auxiliary_weight
        * auxiliary_error
        / (auxiliary_error.detach() + adaptive_epsilon).sqrt()
    )
    return (loss, main_error, auxiliary_error) if return_components else loss


@torch.no_grad()
def sample_imf(model, noise, labels, *, steps=1, omega=1.0, lower=0.0, upper=1.0):
    state = noise
    times = torch.linspace(1, 0, steps + 1, device=noise.device)
    for t, r in itertools.pairwise(times):
        batch_t, batch_r = t.expand(len(noise)), r.expand(len(noise))
        mean = model(
            state,
            batch_r,
            batch_t,
            labels,
            torch.full_like(batch_t, omega),
            torch.full_like(batch_t, lower),
            torch.full_like(batch_t, upper),
        )
        state = state - (t - r) * mean
    return state
