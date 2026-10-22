"""Distill a frozen EDM teacher into a consistency endpoint map."""

import torch
from torch import nn

from dl_utils.diffusion.diffusion_unet import DiffusionUNet
from dl_utils.modern.edm import edm_noise_grid


class ConsistencyModel(nn.Module):
    sigma_min = 0.002
    sigma_data = 0.5

    def __init__(self, network_config):
        super().__init__()
        self.network = DiffusionUNet(**network_config)

    def config(self):
        return {"network_config": self.network.config()}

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
    grid = edm_noise_grid(intervals + 1, clean.device)[:-1].flip(0)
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
    levels = edm_noise_grid(steps + 1, noise.device)[:-2]
    state = 80 * noise
    for index, sigma in enumerate(levels):
        if index:
            state = state + (
                sigma.square() - model.sigma_min**2
            ).sqrt() * torch.randn_like(state)
        state = model(state, sigma.expand(len(noise)), labels)
    return state
