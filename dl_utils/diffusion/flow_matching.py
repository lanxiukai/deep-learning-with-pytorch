"""Velocity integration for pixel-space flow matching and latent SiT.

CFM integrates from noise at t=0 to data at t=1. SiT trains on a data-to-noise
interpolant and generates by integrating its velocity from t=1 to t=0.
"""

import itertools
import math
from typing import Literal

import torch

from dl_utils.diffusion.guidance import guided_prediction


def _integrate_velocity(predict, state, times, solver, on_step=None):
    """Advance along the supplied time grid with Euler or Heun updates."""
    if solver not in ("euler", "heun"):
        raise ValueError("solver must be 'euler' or 'heun'.")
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
    """Integrate from noise at t=1 to the clean latent at t=0 using v = noise - data."""
    if not isinstance(steps, int) or isinstance(steps, bool) or steps < 1:
        raise ValueError("steps must be a positive integer.")
    if not math.isfinite(time_embedding_scale) or time_embedding_scale <= 0:
        raise ValueError("time_embedding_scale must be finite and positive.")

    def predict(state, time):
        return guided_prediction(
            model,
            state,
            time.expand(len(state)) * time_embedding_scale,
            labels,
            guidance,
        )

    times = torch.linspace(1, 0, steps + 1, device=noise.device)
    return _integrate_velocity(predict, noise, times, solver)
