"""EDM preconditioning, sigma-space solvers, consistency distillation and DMD2."""

import copy
import itertools
import math

import torch
from torch import nn

from dl_utils.diffusion.unet import DiffusionUNet

# EDM denoiser and sigma-space sampling.


class EDMPreconditioner(nn.Module):
    sigma_data = 0.5

    def __init__(self, network, sigma_data=0.5):
        super().__init__()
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


def edm_noise_grid(steps, device, *, sigma_min=0.002, sigma_max=80.0, rho=7.0):
    """Power-law sigma schedule followed by the clean endpoint."""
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
    grid = torch.linspace(
        -math.log(sigma_max), -math.log(sigma_min), steps + 1, device=noise.device
    )
    state = noise * sigma_max
    previous = previous_dt = None
    for source, target in itertools.pairwise(grid):
        sigma, next_sigma = (-source).exp(), (-target).exp()
        dt = target - source
        clean = model(state, sigma.expand(len(state)), labels)
        estimate = (
            clean
            if previous is None
            else clean + 0.5 * dt / previous_dt * (clean - previous)
        )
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
        self.network = DiffusionUNet(**network_config)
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


def consistency_loss(student, target, teacher, clean, labels, *, intervals=80):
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
    # Teacher Heun integration and the EMA endpoint are both stopped.
    with torch.no_grad():
        derivative = (noisy - teacher(noisy, high, labels)) / high[:, None, None, None]
        dt = (low - high)[:, None, None, None]
        proposal = noisy + dt * derivative
        endpoint = (proposal - teacher(proposal, low, labels)) / low[
            :, None, None, None
        ]
        paired = noisy + dt * (derivative + endpoint) / 2
        expected = target(paired, low, labels)
    prediction = student(noisy, high, labels)
    return (prediction - expected).square().flatten(1).mean(1)


@torch.no_grad()
def sample_consistency(model, noise, labels, *, steps=1):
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

    def forward(self, x, sigma, labels):
        denoised, features = self.denoiser(x, sigma, labels, return_features=True)
        return denoised, self.discriminator(features).squeeze(-1)


def student_rollout(student, noise, labels, sigmas, *, stop_at=None, track_last=False):
    """Earlier stages are stopped; only the selected stage carries gradients."""
    state = noise * sigmas[0]
    final = len(sigmas) - 1 if stop_at is None else stop_at
    for i in range(final + 1):
        with torch.set_grad_enabled(track_last and i == final):
            clean = student(state, sigmas[i].expand(len(noise)), labels)
        if i < final:
            state = clean.detach() + sigmas[i + 1] * torch.randn_like(clean)
    return clean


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
