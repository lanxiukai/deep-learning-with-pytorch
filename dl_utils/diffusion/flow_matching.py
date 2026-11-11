"""CFM/SiT velocity integration and iMF mean-velocity learning and sampling.

CFM integrates noise to data from t=0 to t=1. SiT and iMF use the opposite
data-to-noise time convention and generate by integrating from t=1 to t=0.

Reading guide: "Core" covers unconditional CFM sampling for foundation lessons
5.0/5.1. "Optional" sections can be skipped while learning basic CFM; read them
later in modern generation order: SiT/REPA (4.0-4.3), then iMF (7.0/7.1).
These labels describe reading order.
"""

import itertools
import math
from typing import Literal, TypedDict, Unpack, cast, overload

import torch
from torch import nn

# Optional: dependencies used by the later SiT/REPA and iMF sections.
from dl_utils.diffusion.data import NUM_CLASSES
from dl_utils.diffusion.ddpm import drop_class_labels, guided_prediction
from dl_utils.diffusion.transformer import (
    Attention,
    DiTBlock,
    position_embedding,
    unpatchify,
)
from dl_utils.diffusion.unet import SinusoidalTimeEmbedding

# Core: unconditional CFM sampling (foundation lessons 5.0/5.1).


@torch.no_grad()
def sample_velocity(
    model,
    noise,
    *,
    steps=50,
    solver: Literal["euler", "heun"] = "heun",
    time_embedding_scale=1000.0,
    on_step=None,
):
    """Integrate dx/dt = v(x,t), from Gaussian noise at 0 to data at 1.

    time_embedding_scale scales the network input; velocity and dt still use t.
    on_step(time, images) observes the initial noise and accepted grid states.
    """
    if solver not in ("euler", "heun"):
        raise ValueError("solver must be 'euler' or 'heun'.")
    times = torch.linspace(0, 1, steps + 1, device=noise.device)
    state = noise
    # Optional: capture sampling states for visualization.
    callback_times = times.tolist() if on_step is not None else []
    if on_step is not None:
        on_step(callback_times[0], state)
    for step, (time, next_time) in enumerate(itertools.pairwise(times), start=1):
        dt = next_time - time
        velocity = model(state, time.expand(len(state)) * time_embedding_scale)
        proposal = state + dt * velocity
        if solver == "heun":
            endpoint = model(
                proposal, next_time.expand(len(state)) * time_embedding_scale
            )
            state = state + dt * (velocity + endpoint) / 2
        else:
            state = proposal
        # Optional: observe the accepted state without another model prediction.
        if on_step is not None:
            on_step(callback_times[step], state)
    return state


# Optional: SiT/REPA (modern lessons 4.0-4.3); skip this section for basic CFM.
# Time sampling is also reused by iMF; generation integrates from t=1 to t=0.


def sample_flow_times(
    shape,
    *,
    device,
    distribution="uniform",
    mean=0.0,
    std=1.0,
    shift=1.0,
):
    """Sample actual data-to-noise times, without reparameterizing the path.

    The rational shift changes the sampling density only. Networks still receive
    t and regress noise - clean, and generation still integrates in t. These
    unweighted objectives intentionally emphasize the selected time density.
    """
    if distribution not in {"uniform", "logit_normal"}:
        raise ValueError("distribution must be 'uniform' or 'logit_normal'.")
    if not math.isfinite(mean) or not math.isfinite(std) or std <= 0:
        raise ValueError("Logit-normal mean must be finite and std positive.")
    if not math.isfinite(shift) or shift <= 0:
        raise ValueError("Time distribution shift must be finite and positive.")
    shape = (shape,) if isinstance(shape, int) else shape
    if distribution == "uniform":
        base = torch.rand(shape, device=device)
    else:
        base = (mean + std * torch.randn(shape, device=device)).sigmoid()
    return shift * base / (1 + (shift - 1) * base)


def _validate_steps(steps):
    if not isinstance(steps, int) or isinstance(steps, bool) or steps < 1:
        raise ValueError("steps must be a positive integer.")


@torch.no_grad()
def sample_sit(
    model,
    noise,
    *,
    labels=None,
    guidance=1.0,
    steps=50,
    solver="heun",
    sde_diffusion=0.2,
    sde_endpoint=1e-3,
    time_embedding_scale=1000.0,
):
    """Integrate velocity in decreasing t; SDE ends with a clean prediction."""
    _validate_steps(steps)
    if solver not in {"euler", "heun", "sde"}:
        raise ValueError("solver must be 'euler', 'heun' or 'sde'.")
    if not math.isfinite(sde_diffusion) or sde_diffusion < 0:
        raise ValueError("sde_diffusion must be finite and nonnegative.")
    if not 0 < sde_endpoint < 1:
        raise ValueError("sde_endpoint must lie strictly between 0 and 1.")
    if not math.isfinite(time_embedding_scale) or time_embedding_scale <= 0:
        raise ValueError("time_embedding_scale must be finite and positive.")
    end = sde_endpoint if solver == "sde" else 0
    times = torch.linspace(1, end, steps + 1, device=noise.device)
    state = noise.clone()
    for t, next_t in itertools.pairwise(times):
        velocity = guided_prediction(
            model, state, t.expand(len(state)) * time_embedding_scale, labels, guidance
        )
        h = next_t - t
        if solver == "sde":
            score = -(state + (1 - t) * velocity) / t
            state = state + h * (velocity - 0.5 * sde_diffusion**2 * score)
            if sde_diffusion > 0:
                state = state + (-h).sqrt() * sde_diffusion * torch.randn_like(state)
        else:
            proposal = state + h * velocity
            if solver == "heun":
                last = guided_prediction(
                    model,
                    proposal,
                    next_t.expand(len(state)) * time_embedding_scale,
                    labels,
                    guidance,
                )
                state = state + h * (velocity + last) / 2
            else:
                state = proposal
    if solver == "sde":
        velocity = guided_prediction(
            model,
            state,
            times[-1].expand(len(state)) * time_embedding_scale,
            labels,
            guidance,
        )
        state = state - times[-1] * velocity
    return state


# Optional: iMF (modern lessons 7.0/7.1); skip this section for basic CFM.
# Objective types, Transformer network, stopped-JVP training and sampling.


class ImfObjectiveOptions(TypedDict, total=False):
    label_dropout: float
    equal_time_probability: float
    full_interval_probability: float
    max_guidance: float
    guidance_lower_max: float
    guidance_upper_min: float
    adaptive_epsilon: float
    adaptive_exponent: float
    auxiliary_weight: float
    guidance_enabled: bool
    time_distribution: str
    time_mean: float
    time_std: float
    time_shift: float


class ImfLossDetails(TypedDict):
    main_mse: torch.Tensor
    auxiliary_mse: torch.Tensor
    r: torch.Tensor
    t: torch.Tensor
    jvp_rms: torch.Tensor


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
    """Mean velocity with boundary reuse or a directly supervised auxiliary head."""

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
        auxiliary_head=True,
        conditioning="tokens",
        time_embedding_scale=1000.0,
    ):
        super().__init__()
        if conditioning not in {"tokens", "adaln"}:
            raise ValueError("conditioning must be 'tokens' or 'adaln'.")
        if image_size < 1 or patch_size < 1 or image_size % patch_size:
            raise ValueError("image_size must be divisible by a positive patch_size.")
        if dim < 4 or dim % 4 or depth < 1:
            raise ValueError(
                "Transformer width must be divisible by 4 and depth positive."
            )
        if not math.isfinite(time_embedding_scale) or time_embedding_scale <= 0:
            raise ValueError("time_embedding_scale must be finite and positive.")
        self._config = {
            "image_size": image_size,
            "in_channels": in_channels,
            "out_channels": out_channels,
            "dim": dim,
            "depth": depth,
            "heads": heads,
            "patch_size": patch_size,
            "num_classes": num_classes,
            "auxiliary_head": auxiliary_head,
            "conditioning": conditioning,
            "time_embedding_scale": time_embedding_scale,
        }
        self.sample_size, self.in_channels, self.out_channels = (
            image_size,
            in_channels,
            out_channels,
        )
        self.patch_size, self.dim, self.num_classes = patch_size, dim, num_classes
        self.auxiliary_head, self.conditioning = auxiliary_head, conditioning
        self.time_embedding_scale = time_embedding_scale
        self.patch = nn.Conv2d(in_channels, dim, patch_size, patch_size)
        self.time = nn.Sequential(
            SinusoidalTimeEmbedding(dim),
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )
        # The extra entry at index num_classes represents the null condition.
        self.classes = nn.Embedding(num_classes + 1, dim)
        if conditioning == "tokens":
            self.slots = nn.Parameter(torch.randn(6, dim) * 0.02)
            self.blocks = nn.ModuleList(
                [ContextBlock(dim, heads) for _ in range(depth)]
            )
        else:
            self.blocks = nn.ModuleList([DiTBlock(dim, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim, elementwise_affine=False)
        if conditioning == "adaln":
            modulation = nn.Linear(dim, 2 * dim)
            self.final_modulation = nn.Sequential(nn.SiLU(), modulation)
            nn.init.zeros_(modulation.weight)
            nn.init.zeros_(modulation.bias)
        self.output = nn.Linear(dim, patch_size**2 * out_channels)
        self.velocity_head = (
            nn.Linear(dim, patch_size**2 * out_channels) if auxiliary_head else None
        )
        for layer in (self.output, self.velocity_head):
            if layer is not None:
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
                (len(state),), self.num_classes, device=state.device, dtype=torch.long
            )
        omega = torch.ones_like(t) if omega is None else omega
        lower = torch.zeros_like(t) if lower is None else lower
        upper = torch.ones_like(t) if upper is None else upper
        conditions = torch.stack(
            [
                self.time(r * self.time_embedding_scale),
                self.time(t * self.time_embedding_scale),
                self.classes(labels),
                self.time(omega.log() * self.time_embedding_scale),
                self.time(lower * self.time_embedding_scale),
                self.time(upper * self.time_embedding_scale),
            ],
            1,
        )
        patches = self.patch(state)
        height, width = patches.shape[-2:]
        tokens = patches.flatten(2).transpose(1, 2) + position_embedding(
            height, width, self.dim, state.device
        )
        if self.conditioning == "tokens":
            tokens = torch.cat((conditions + self.slots, tokens), 1)
            for block in self.blocks:
                tokens = block(tokens)
            tokens = self.norm(tokens[:, 6:])
        else:
            condition = conditions.sum(1)
            for block in self.blocks:
                tokens = block(tokens, condition)
            bias, scale = self.final_modulation(condition)[:, None].chunk(2, -1)
            tokens = self.norm(tokens) * (1 + scale) + bias
        mean = unpatchify(
            self.output(tokens), height, width, self.patch_size, self.out_channels
        )
        if return_velocity:
            if self.velocity_head is None:
                raise ValueError("Boundary reuse has no auxiliary velocity head.")
            velocity = unpatchify(
                self.velocity_head(tokens),
                height,
                width,
                self.patch_size,
                self.out_channels,
            )
            return mean, velocity
        return mean


def induced_velocity(
    model, state, r, t, labels, omega, lower, upper, velocity, *, return_jvp=False
):
    mean, derivative = cast(
        tuple[torch.Tensor, torch.Tensor],
        torch.func.jvp(
            lambda z, start, end: model(z, start, end, labels, omega, lower, upper),
            (state, r, t),
            (velocity.detach(), torch.zeros_like(r), torch.ones_like(t)),
            has_aux=False,
        ),
    )
    # The JVP value is a target correction, not another gradient path.
    induced = mean + (t - r)[:, None, None, None] * derivative.detach()
    return (induced, derivative.detach()) if return_jvp else induced


@overload
def imf_loss(
    model,
    clean,
    labels,
    *,
    return_details: Literal[True],
    return_components: bool = False,
    **options: Unpack[ImfObjectiveOptions],
) -> tuple[torch.Tensor, ImfLossDetails]: ...


@overload
def imf_loss(
    model,
    clean,
    labels,
    *,
    return_components: Literal[True],
    return_details: Literal[False] = False,
    **options: Unpack[ImfObjectiveOptions],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]: ...


@overload
def imf_loss(
    model,
    clean,
    labels,
    *,
    return_components: Literal[False] = False,
    return_details: Literal[False] = False,
    **options: Unpack[ImfObjectiveOptions],
) -> torch.Tensor: ...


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
    adaptive_exponent=0.5,
    auxiliary_weight=1.0,
    guidance_enabled=True,
    time_distribution="logit_normal",
    time_mean=0.0,
    time_std=1.0,
    time_shift=1.0,
    return_components=False,
    return_details=False,
):
    """Regress the stopped-JVP induced field, optionally with learned guidance.

    Setting model.auxiliary_head=False selects genuine u(z,t,t) boundary reuse.
    An auxiliary head must have positive direct supervision, because the stopped
    JVP cannot train its independent parameters. p=0 gives ordinary MSE.
    """
    if not 0 <= equal_time_probability <= 1 or not 0 <= full_interval_probability <= 1:
        raise ValueError("Time-mixture probabilities must lie in [0, 1].")
    if not 0 <= label_dropout <= 1:
        raise ValueError("label_dropout must lie in [0, 1].")
    if not math.isfinite(max_guidance) or max_guidance < 1:
        raise ValueError("max_guidance must be finite and at least 1.")
    if not 0 <= guidance_lower_max <= guidance_upper_min <= 1:
        raise ValueError(
            "Guidance bounds must satisfy 0 <= lower_max <= upper_min <= 1."
        )
    if not math.isfinite(adaptive_epsilon) or adaptive_epsilon <= 0:
        raise ValueError("adaptive_epsilon must be finite and positive.")
    if not math.isfinite(adaptive_exponent) or adaptive_exponent < 0:
        raise ValueError("adaptive_exponent must be finite and nonnegative.")
    if not math.isfinite(auxiliary_weight) or auxiliary_weight < 0:
        raise ValueError("auxiliary_weight must be finite and nonnegative.")
    if model.auxiliary_head and auxiliary_weight == 0:
        raise ValueError(
            "An auxiliary head needs positive auxiliary_weight; disable the head for boundary reuse."
        )
    batch = len(clean)
    r, t = (
        sample_flow_times(
            (2, batch),
            device=clean.device,
            distribution=time_distribution,
            mean=time_mean,
            std=time_std,
            shift=time_shift,
        )
        .sort(0)
        .values.unbind(0)
    )
    r = torch.where(torch.rand_like(t) < equal_time_probability, t, r)
    noise = torch.randn_like(clean)
    state = (1 - t[:, None, None, None]) * clean + t[:, None, None, None] * noise
    target = noise - clean
    if guidance_enabled:
        labels, dropped = drop_class_labels(
            labels,
            num_classes=model.num_classes,
            probability=label_dropout,
            return_mask=True,
        )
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
    else:
        dropped = torch.zeros(batch, device=clean.device, dtype=torch.bool)
        omega, lower, upper = (
            torch.ones_like(t),
            torch.zeros_like(t),
            torch.ones_like(t),
        )
    effective = torch.where((t >= lower) & (t <= upper), omega, 1)
    if model.auxiliary_head:
        _, velocity = model(
            state, t, t, labels, effective, lower, upper, return_velocity=True
        )
    else:
        # A detached direction is sufficient: only the explicit mean prediction
        # and optional direct auxiliary loss participate in parameter gradients.
        with torch.no_grad():
            velocity = model(state, t, t, labels, effective, lower, upper)
    guided = target
    if guidance_enabled:
        with torch.no_grad():
            if model.auxiliary_head:
                _, unconditional = model(
                    state,
                    t,
                    t,
                    None,
                    torch.ones_like(t),
                    lower,
                    upper,
                    return_velocity=True,
                )
            else:
                unconditional = model(
                    state, t, t, None, torch.ones_like(t), lower, upper
                )
            guided = target + (1 - 1 / effective)[:, None, None, None] * (
                velocity.detach() - unconditional
            )
            guided = torch.where(dropped[:, None, None, None], target, guided)
    induced, jvp = induced_velocity(
        model, state, r, t, labels, omega, lower, upper, velocity, return_jvp=True
    )
    main_error = (induced - guided).square().flatten(1).mean(1)
    loss = main_error / (main_error.detach() + adaptive_epsilon).pow(adaptive_exponent)
    auxiliary_error = torch.zeros_like(main_error)
    if model.auxiliary_head:
        auxiliary_error = (velocity - guided).square().flatten(1).mean(1)
        loss = loss + auxiliary_weight * auxiliary_error / (
            auxiliary_error.detach() + adaptive_epsilon
        ).pow(adaptive_exponent)
    if return_details:
        return loss, {
            "main_mse": main_error,
            "auxiliary_mse": auxiliary_error,
            "r": r.detach(),
            "t": t.detach(),
            "jvp_rms": jvp.square().flatten(1).mean(1).sqrt(),
        }
    return (loss, main_error, auxiliary_error) if return_components else loss


@torch.no_grad()
def sample_imf(model, noise, labels, *, steps=1, omega=1.0, lower=0.0, upper=1.0):
    _validate_steps(steps)
    if not math.isfinite(omega) or omega < 1:
        raise ValueError("omega must be finite and at least 1.")
    if not 0 <= lower <= upper <= 1:
        raise ValueError("Guidance interval must satisfy 0 <= lower <= upper <= 1.")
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
