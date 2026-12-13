"""Velocity integration for pixel-space flow matching and latent SiT.

CFM integrates from noise at t=0 to data at t=1. SiT trains on a data-to-noise
interpolant and generates by integrating its velocity from t=1 to t=0.
"""

import itertools
from typing import Literal

import torch

from dl_utils.diffusion.guidance import guided_prediction


def _integrate_velocity(predict, state, times, solver, on_step=None):
    """Advance along the supplied time grid with Euler or Heun updates."""
    # Optional: capture sampling states for visualization.
    callback_times = times.tolist() if on_step is not None else []
    if on_step is not None:
        on_step(callback_times[0], state)
    for step, (time, next_time) in enumerate(itertools.pairwise(times), start=1):
        dt = next_time - time
        velocity = predict(state, time)
        proposal = state + dt * velocity
        if solver == "heun":
            endpoint = predict(proposal, next_time)
            state = state + dt * (velocity + endpoint) / 2
        else:
            state = proposal
        # Optional: observe the accepted state without another model prediction.
        if on_step is not None:
            on_step(callback_times[step], state)
    return state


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
    """Integrate from Gaussian noise at t=0 to data at t=1.

    on_step(time, images) observes the initial noise and each accepted grid state.
    """

    def predict(state, time):
        return model(state, time.expand(len(state)) * time_embedding_scale)

    times = torch.linspace(0, 1, steps + 1, device=noise.device)
    return _integrate_velocity(predict, noise, times, solver, on_step)


@torch.no_grad()
def sample_sit(
    model,
    noise,
    *,
    labels=None,
    guidance=1.0,
    steps=50,
    solver: Literal["euler", "heun"] = "heun",
    time_embedding_scale=1000.0,
):
    """Solve the SiT ODE from noise at t=1 to data at t=0 with optional CFG."""
    times = torch.linspace(1, 0, steps + 1, device=noise.device)

    def predict(state, time):
        return guided_prediction(
            model,
            state,
            time.expand(len(state)) * time_embedding_scale,
            labels,
            guidance,
        )

    return _integrate_velocity(predict, noise, times, solver)


@torch.no_grad()
def sample_sit_sde(
    model,
    noise,
    *,
    labels=None,
    c=1.0,
    steps=50,
    time_embedding_scale=1000.0,
):
    """Take steps - 1 reverse SDE steps, then estimate the clean endpoint.

    The final positive grid time is delta = 1 / steps. With c=0 the whole
    trajectory matches class-conditional Euler on the same grid.
    """
    times = torch.linspace(1, 0, steps + 1, device=noise.device)[:-1]

    def predict(state, time):
        return model(state, time.expand(len(state)) * time_embedding_scale, labels)

    state = noise
    for time, next_time in itertools.pairwise(times):
        dt = next_time - time
        velocity = predict(state, time)
        # With score = -epsilon / t and g(t)^2 = 2ct, the drift is v + c * epsilon.
        epsilon = state + (1 - time) * velocity
        state = state + dt * (velocity + c * epsilon)
        if c > 0:
            state = state + (-2 * c * time * dt).sqrt() * torch.randn_like(state)

    delta = times[-1]
    return state - delta * predict(state, delta)
