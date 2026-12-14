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
    # Grid states and velocities have shape (B, C, H, W).
    # Use Python scalars for the optional trajectory callback at each endpoint.
    callback_times = times.tolist() if on_step is not None else []
    if on_step is not None:
        on_step(callback_times[0], state)
    # Consecutive grid points give signed steps. Callback index 0 is the input.
    for step, (time, next_time) in enumerate(itertools.pairwise(times), start=1):
        dt = next_time - time
        velocity = predict(state, time)
        # Euler advances with the velocity at the start of the interval.
        proposal = state + dt * velocity
        if solver == "heun":
            # Evaluate the velocity at the trial endpoint. Advance from the
            # interval's starting state using the average of both velocities.
            endpoint = predict(proposal, next_time)
            state = state + dt * (velocity + endpoint) / 2
        else:
            state = proposal
        # Report the accepted state at the destination time.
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
        # Expand the scalar time to (B,) and scale it for the model's embedding.
        return model(state, time.expand(len(state)) * time_embedding_scale)

    # Use a (steps + 1,) time grid to cover steps integration intervals.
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
    # The shared Euler/Heun loop gets negative dt from this descending grid.
    times = torch.linspace(1, 0, steps + 1, device=noise.device)

    def predict(state, time):
        # Pass scaled times (B,) and apply optional CFG to the latent velocity.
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
    # Keep delta as the last point of the stochastic integration grid.
    times = torch.linspace(1, 0, steps + 1, device=noise.device)[:-1]

    def predict(state, time):
        # Pass class labels and scaled times (B,) directly to the velocity model.
        return model(state, time.expand(len(state)) * time_embedding_scale, labels)

    # State, velocity, and the noise estimate all have shape (B, C_z, H_z, W_z).
    state = noise
    for time, next_time in itertools.pairwise(times):
        dt = next_time - time
        velocity = predict(state, time)
        # From z_t = (1 - t) * z_0 + t * epsilon and v = epsilon - z_0,
        # estimate epsilon using the current state and predicted velocity.
        epsilon = state + (1 - time) * velocity
        # Substitute score = -epsilon / t and g(t)^2 = 2 * c * t into the
        # reverse drift v - g(t)^2 * score / 2 to get v + c * epsilon.
        state = state + dt * (velocity + c * epsilon)
        if c > 0:
            # The Gaussian increment has variance g(t)^2 * (-dt) since dt < 0.
            state = state + (-2 * c * time * dt).sqrt() * torch.randn_like(state)

    # Estimate the clean endpoint from z_0 = z_delta - delta * v.
    delta = times[-1]
    return state - delta * predict(state, delta)
