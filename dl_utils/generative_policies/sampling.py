"""DDPM and full Euler flow generation with declared network-call counts."""

import math

import torch


class ActionDDPM:
    """Cosine variance schedule, epsilon objective, fixed posterior variance."""

    def __init__(self, steps: int):
        time = torch.linspace(0, 1, steps + 1)
        cumulative = torch.cos((time + 0.008) / 1.008 * math.pi / 2).square()
        cumulative = cumulative / cumulative[0]
        self.betas = (1 - cumulative[1:] / cumulative[:-1]).clamp(max=0.999)
        self.alphas = 1 - self.betas
        self.alpha_bar = self.alphas.cumprod(0)
        previous = torch.cat((torch.ones(1), self.alpha_bar[:-1]))
        self.posterior_variance = self.betas * (1 - previous) / (1 - self.alpha_bar)
        self.steps = steps

    def add_noise(self, clean, noise, timesteps):
        cumulative = self.alpha_bar.to(clean.device)[timesteps, None, None]
        return cumulative.sqrt() * clean + (1 - cumulative).sqrt() * noise

    def reverse_step(self, noisy, predicted_noise, timestep: int, noise):
        beta, alpha, cumulative = (
            array.to(noisy.device)[timestep]
            for array in (self.betas, self.alphas, self.alpha_bar)
        )
        # Estimate and clip x0, then use its exact DDPM posterior mean.
        clean = (
            (noisy - (1 - cumulative).sqrt() * predicted_noise) / cumulative.sqrt()
        ).clamp(-1, 1)
        previous = (
            self.alpha_bar.to(noisy.device)[timestep - 1]
            if timestep
            else torch.ones((), device=noisy.device)
        )
        mean = (
            beta * previous.sqrt() / (1 - cumulative) * clean
            + (1 - previous) * alpha.sqrt() / (1 - cumulative) * noisy
        )
        if timestep == 0:
            return mean
        return mean + self.posterior_variance.to(noisy.device)[timestep].sqrt() * noise

    @torch.no_grad()
    def sample(
        self,
        model,
        observations,
        *,
        prediction_horizon: int,
        action_dim: int,
        generator: torch.Generator,
    ):
        actions = torch.randn(
            (len(observations), prediction_horizon, action_dim),
            generator=generator,
            device=observations.device,
        )
        condition = model.encode_observations(observations)
        for timestep in reversed(range(self.steps)):
            times = torch.full(
                (len(observations),),
                timestep,
                device=observations.device,
                dtype=torch.long,
            )
            predicted = model(actions, times, condition, encoded=True)
            noise = (
                torch.randn(actions.shape, generator=generator, device=actions.device)
                if timestep
                else torch.zeros_like(actions)
            )
            actions = self.reverse_step(actions, predicted, timestep, noise)
        return actions.clamp(-1, 1), self.steps


@torch.no_grad()
def integrate_flow(teacher, observations, noise, *, steps: int):
    if steps < 1:
        raise ValueError("Flow integration requires at least one complete Euler step.")
    actions = noise.clone()
    for index in range(steps):
        time = torch.full(
            (*actions.shape[:-1], 1), index / steps, device=actions.device
        )
        actions = actions + teacher(observations, actions, time) / steps
    return actions.clamp(-1, 1), steps


def execution_window(actions, *, observation_horizon: int, execution_horizon: int):
    start = observation_horizon - 1
    if (
        start < 0
        or execution_horizon < 1
        or start + execution_horizon > actions.shape[-2]
    ):
        raise ValueError(
            "Require observation_horizon-1+execution_horizon <= prediction_horizon."
        )
    return actions[..., start : start + execution_horizon, :]
