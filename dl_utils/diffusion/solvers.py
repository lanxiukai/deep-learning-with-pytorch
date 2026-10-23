"""Classifier-free guidance and velocity, EDM and SiT numerical solvers."""

import itertools
import math

import torch


def guided_prediction(model, state, time, labels, guidance):
    conditional = model(state, time, labels)
    if labels is None or guidance == 1:
        return conditional
    unconditional = model(state, time, None)
    return unconditional + guidance * (conditional - unconditional)


@torch.no_grad()
def sample_velocity(model, noise, *, steps=50, solver="heun"):
    """Integrate dx/dt = v(x,t), from Gaussian noise at 0 to data at 1."""
    times = torch.linspace(0, 1, steps + 1, device=noise.device)
    state = noise
    for time, next_time in itertools.pairwise(times):
        dt = next_time - time
        velocity = model(state, time.expand(len(state)) * 1000)
        proposal = state + dt * velocity
        if solver == "heun":
            endpoint = model(proposal, next_time.expand(len(state)) * 1000)
            state = state + dt * (velocity + endpoint) / 2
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


@torch.no_grad()
def sample_sit(
    model,
    noise,
    *,
    labels=None,
    guidance=1.0,
    steps=50,
    solver="heun",
):
    end = 1e-3 if solver == "sde" else 0
    times = torch.linspace(1, end, steps + 1, device=noise.device)
    state = noise.clone()
    for t, next_t in itertools.pairwise(times):
        velocity = guided_prediction(
            model, state, t.expand(len(state)) * 1000, labels, guidance
        )
        h = next_t - t
        if solver == "sde":
            score = -(state + (1 - t) * velocity) / t
            state = (
                state
                + h * (velocity - 0.5 * 0.2**2 * score)
                + (-h).sqrt() * 0.2 * torch.randn_like(state)
            )
        else:
            proposal = state + h * velocity
            if solver == "heun":
                last = guided_prediction(
                    model, proposal, next_t.expand(len(state)) * 1000, labels, guidance
                )
                state = state + h * (velocity + last) / 2
            else:
                state = proposal
    if solver == "sde":
        velocity = guided_prediction(
            model, state, times[-1].expand(len(state)) * 1000, labels, guidance
        )
        state = state - times[-1] * velocity
    return state
