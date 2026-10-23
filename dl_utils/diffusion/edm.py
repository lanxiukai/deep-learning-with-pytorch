"""EDM denoising preconditioning and sigma-space Euler/Heun sampling."""

import itertools

import torch
from torch import nn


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
