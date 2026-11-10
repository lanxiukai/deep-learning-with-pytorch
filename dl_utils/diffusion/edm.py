"""EDM preconditioning, sigma-space solvers, consistency distillation and DMD2."""

import copy
import itertools
import math

import torch
from torch import nn

from dl_utils.diffusion.unet import TimeConditionedUNet

# EDM denoiser and sigma-space sampling.


class EDMPreconditioner(nn.Module):
    sigma_data = 0.5

    def __init__(self, network, sigma_data=0.5):
        super().__init__()
        if not math.isfinite(sigma_data) or sigma_data <= 0:
            raise ValueError("sigma_data must be finite and positive.")
        self.network = network
        self.sigma_data = sigma_data

    def config(self):
        return {"network_config": self.network.config(), "sigma_data": self.sigma_data}

    def forward(self, noisy, sigma, labels=None, *, return_features=False):
        s = sigma[:, None, None, None]
        denominator = (s.square() + self.sigma_data**2).sqrt()
        c_skip = self.sigma_data**2 / denominator.square()
        c_out = s * self.sigma_data / denominator
        # This U-Net embeds time in coordinates scaled by 1000.
        residual = self.network(
            noisy / denominator,
            sigma.log() * 250,
            labels,
            return_features=return_features,
        )
        if return_features:
            residual, features = residual
            return c_skip * noisy + c_out * residual, features
        return c_skip * noisy + c_out * residual


def _validate_noise_schedule(steps, sigma_min, sigma_max, rho=7.0):
    if not isinstance(steps, int) or isinstance(steps, bool) or steps < 1:
        raise ValueError("steps must be a positive integer.")
    if not all(math.isfinite(value) for value in (sigma_min, sigma_max, rho)):
        raise ValueError("Noise schedule parameters must be finite.")
    if not 0 < sigma_min < sigma_max or rho <= 0:
        raise ValueError("Require 0 < sigma_min < sigma_max and rho > 0.")


def validate_edm_teacher(teacher, state, *, num_classes, classes=None):
    """Reject incompatible teachers before a distillation run changes its outputs."""
    if not isinstance(teacher, EDMPreconditioner) or state["kind"] != "edm":
        raise ValueError("Distillation requires an EDM denoiser checkpoint.")
    if state["algorithm"]["task"] != "edm":
        raise ValueError("The teacher must be a trained EDM denoiser, not a student.")
    network = teacher.network
    if network.num_classes != num_classes:
        raise ValueError("The teacher must use the training dataset's class count.")
    if network.in_channels != 3 or network.out_channels != 3:
        raise ValueError("The image distillation lessons require an RGB teacher.")
    if network.extra_noise_condition:
        raise ValueError("The teacher cannot require an extra noise condition.")
    data = state["data_config"]
    teacher_classes = data["classes"]
    if classes is not None and tuple(teacher_classes) != tuple(classes):
        raise ValueError("Teacher and training class mappings must match.")
    if data["image_size"] != network.sample_size:
        raise ValueError("Teacher model and dataset image sizes must match.")
    teacher.eval().requires_grad_(False)


def edm_noise_grid(steps, device, *, sigma_min=0.002, sigma_max=80.0, rho=7.0):
    """Power-law sigma schedule followed by the clean endpoint."""
    _validate_noise_schedule(steps, sigma_min, sigma_max, rho)
    ramp = torch.linspace(0, 1, steps, device=device)
    sigmas = (
        sigma_max ** (1 / rho)
        + ramp * (sigma_min ** (1 / rho) - sigma_max ** (1 / rho))
    ).pow(rho)
    return torch.cat((sigmas, sigmas.new_zeros(1)))


@torch.no_grad()
def sample_edm(
    model,
    noise,
    labels=None,
    *,
    steps=50,
    solver="heun",
    sigma_min=0.002,
    sigma_max=80.0,
    rho=7.0,
):
    if solver not in ("euler", "heun"):
        raise ValueError("solver must be euler or heun.")
    sigmas = edm_noise_grid(
        steps, noise.device, sigma_min=sigma_min, sigma_max=sigma_max, rho=rho
    )
    state = noise * sigmas[0]
    for sigma, next_sigma in itertools.pairwise(sigmas):
        denoised = model(state, sigma.expand(len(state)), labels)
        derivative = (state - denoised) / sigma
        dt = next_sigma - sigma
        proposal = state + dt * derivative
        # Heun must not divide by sigma=0 at the final endpoint.
        if solver == "heun" and next_sigma > 0:
            endpoint = (
                proposal - model(proposal, next_sigma.expand(len(state)), labels)
            ) / next_sigma
            state = state + dt * (derivative + endpoint) / 2
        else:
            state = proposal
    return state


@torch.no_grad()
def sample_dpmpp(
    model, noise, *, labels=None, steps=25, sigma_min=0.002, sigma_max=80.0
):
    """DPM-Solver++(2M) for the additive-noise EDM denoiser."""
    _validate_noise_schedule(steps, sigma_min, sigma_max)
    grid = torch.linspace(
        -math.log(sigma_max), -math.log(sigma_min), steps + 1, device=noise.device
    )
    state = noise * sigma_max
    previous = previous_dt = None
    for source, target in itertools.pairwise(grid):
        sigma, next_sigma = (-source).exp(), (-target).exp()
        dt = target - source
        clean = model(state, sigma.expand(len(state)), labels)
        if previous is None:
            estimate = clean
        else:
            assert previous_dt is not None
            estimate = clean + 0.5 * dt / previous_dt * (clean - previous)
        state = next_sigma / sigma * state - torch.expm1(-dt) * estimate
        previous, previous_dt = clean, dt
    return model(state, (-grid[-1]).exp().expand(len(state)), labels)


# Consistency distillation and DMD2 student/critic helpers.


class ConsistencyModel(nn.Module):
    sigma_min = 0.002
    sigma_data = 0.5

    def __init__(
        self, network_config, sigma_min=0.002, sigma_max=80.0, rho=7.0, sigma_data=0.5
    ):
        super().__init__()
        _validate_noise_schedule(1, sigma_min, sigma_max, rho)
        if not math.isfinite(sigma_data) or sigma_data <= 0:
            raise ValueError("sigma_data must be finite and positive.")
        self.network = TimeConditionedUNet(**network_config)
        self.sigma_min, self.sigma_max, self.rho, self.sigma_data = (
            sigma_min,
            sigma_max,
            rho,
            sigma_data,
        )

    def config(self):
        return {
            "network_config": self.network.config(),
            "sigma_min": self.sigma_min,
            "sigma_max": self.sigma_max,
            "rho": self.rho,
            "sigma_data": self.sigma_data,
        }

    def forward(self, state, sigma, labels=None):
        s = sigma[:, None, None, None]
        skip = self.sigma_data**2 / ((s - self.sigma_min).square() + self.sigma_data**2)
        out = (
            self.sigma_data
            * (s - self.sigma_min)
            / (s.square() + self.sigma_data**2).sqrt()
        )
        residual = self.network(
            state / (s.square() + self.sigma_data**2).sqrt(), sigma.log() * 250, labels
        )
        return skip * state + out * residual


def consistency_loss(
    student,
    target,
    teacher,
    clean,
    labels,
    *,
    intervals=80,
    solver="heun",
    return_details=False,
):
    if solver not in ("euler", "heun"):
        raise ValueError("Consistency pair solver must be euler or heun.")
    _validate_noise_schedule(
        intervals, student.sigma_min, student.sigma_max, student.rho
    )
    grid = edm_noise_grid(
        intervals + 1,
        clean.device,
        sigma_min=student.sigma_min,
        sigma_max=student.sigma_max,
        rho=student.rho,
    )[:-1].flip(0)
    index = torch.randint(intervals, (len(clean),), device=clean.device)
    low, high = grid[index], grid[index + 1]
    noisy = clean + high[:, None, None, None] * torch.randn_like(clean)
    # Teacher integration and the EMA endpoint are both stopped.
    with torch.no_grad():
        derivative = (noisy - teacher(noisy, high, labels)) / high[:, None, None, None]
        dt = (low - high)[:, None, None, None]
        proposal = noisy + dt * derivative
        paired = proposal
        if solver == "heun":
            endpoint = (proposal - teacher(proposal, low, labels)) / low[
                :, None, None, None
            ]
            paired = noisy + dt * (derivative + endpoint) / 2
        expected = target(paired, low, labels)
    prediction = student(noisy, high, labels)
    loss = (prediction - expected).square().flatten(1).mean(1)
    if return_details:
        return loss, {
            "interval": index.detach(),
            "teacher_nfe": 2 if solver == "heun" else 1,
        }
    return loss


@torch.no_grad()
def sample_consistency(model, noise, labels=None, *, steps=1):
    _validate_noise_schedule(steps, model.sigma_min, model.sigma_max, model.rho)
    levels = edm_noise_grid(
        steps + 1,
        noise.device,
        sigma_min=model.sigma_min,
        sigma_max=model.sigma_max,
        rho=model.rho,
    )[:-2]
    state = model.sigma_max * noise
    for index, sigma in enumerate(levels):
        if index:
            state = state + (
                sigma.square() - model.sigma_min**2
            ).sqrt() * torch.randn_like(state)
        state = model(state, sigma.expand(len(noise)), labels)
    return state


class FakeScoreCritic(nn.Module):
    def __init__(self, teacher):
        super().__init__()
        self.denoiser = copy.deepcopy(teacher).requires_grad_(True)
        self.discriminator = nn.Linear(teacher.network.hidden_dims[-1], 1)

    def forward(self, x, sigma, labels=None):
        denoised, features = self.denoiser(x, sigma, labels, return_features=True)
        return denoised, self.discriminator(features).squeeze(-1)


def validate_student_sigmas(sigmas):
    """Validate a saved DMD inference grid before beginning evaluation."""
    if sigmas.ndim != 1 or len(sigmas) == 0:
        raise ValueError("Student sigmas must be a nonempty vector.")
    if not torch.isfinite(sigmas).all() or (sigmas <= 0).any():
        raise ValueError("Student sigmas must be finite and positive.")
    if (sigmas[1:] >= sigmas[:-1]).any():
        raise ValueError("Student sigmas must be strictly decreasing.")


def student_rollout(student, noise, labels, sigmas, *, stop_at=None, track_last=False):
    """Earlier stages are stopped; only the selected stage carries gradients."""
    validate_student_sigmas(sigmas)
    state = noise * sigmas[0]
    final = len(sigmas) - 1 if stop_at is None else stop_at
    if not isinstance(final, int) or not 0 <= final < len(sigmas):
        raise ValueError("stop_at must index the student sigma vector.")
    track_gradients = torch.is_grad_enabled() and track_last
    for i in range(final):
        with torch.no_grad():
            clean = student(state, sigmas[i].expand(len(noise)), labels)
            state = clean + sigmas[i + 1] * torch.randn_like(clean)
    with torch.set_grad_enabled(track_gradients):
        return student(state, sigmas[final].expand(len(noise)), labels)


def dm_surrogate(student_images, real_denoised, fake_denoised):
    """Normalized denoiser difference = a reweighted score-difference direction.

    This scalar is a gradient carrier, not a KL estimate. Sigma-squared weight
    cancels the additive-path score denominator, before per-image normalization.
    """
    normalizer = (
        (student_images.detach() - real_denoised)
        .abs()
        .flatten(1)
        .mean(1)
        .clamp_min(1e-5)
    )
    direction = (fake_denoised - real_denoised) / normalizer[:, None, None, None]
    target = (student_images - direction).detach()
    loss = 0.5 * (student_images - target).square().flatten(1).mean(1)
    return loss, direction.detach().square().mean().sqrt()
