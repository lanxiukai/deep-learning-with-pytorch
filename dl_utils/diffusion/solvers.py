"""Classifier-free guidance and noise-to-data Euler/Heun integration."""

import itertools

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
