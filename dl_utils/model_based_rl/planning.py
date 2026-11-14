"""TS-infinity scoring and CEM updates for the A1 modeling/planning interface.

Real termination stops particle propagation; the finite planning horizon uses
zero leaf value. Callers choose a scored candidate and execute its first action.
The fitted CEM mean parameterizes the next search population.
"""

import torch


@torch.no_grad()
def particle_returns(
    model,
    environment,
    observation,
    sequences,
    *,
    particles: int,
    gamma: float,
    generator,
):
    """Average sampled outcomes; a particle's model member stays fixed in time.

    Stratified member assignment uses equal particles per ensemble member, as in
    the fixed PETS TSinf reference. Known reward and true termination functions
    operate on physical states. No true environment dynamics are queried.
    """
    if particles < 1 or particles % model.num_members:
        raise ValueError("Particle count must be a positive multiple of ensemble size.")
    candidates, horizon, action_dim = sequences.shape
    states = (
        torch.as_tensor(observation, dtype=torch.float32)
        .expand(candidates * particles, -1)
        .clone()
    )
    member_ids = (torch.arange(particles) % model.num_members).repeat(candidates)
    alive = torch.ones(candidates * particles, dtype=torch.bool)
    returns = torch.zeros(candidates * particles)
    costs = {
        "model_samples": 0,
        "model_forward_calls": 0,
        "candidate_sequences": candidates,
        "particle_trajectories": candidates * particles,
    }
    for depth in range(horizon):
        indices = torch.nonzero(alive, as_tuple=True)[0]
        if len(indices) == 0:
            break
        actions = (
            sequences[:, depth, None, :]
            .expand(-1, particles, action_dim)
            .reshape(-1, action_dim)
        )
        successors, count = model.sample(
            states[indices], actions[indices], member_ids[indices], generator=generator
        )
        reward = torch.as_tensor(
            environment.reward_fn(
                states[indices].numpy(), actions[indices].numpy(), successors.numpy()
            ),
            dtype=torch.float32,
        )
        terminated = torch.as_tensor(
            environment.termination_fn(successors.numpy()), dtype=torch.bool
        )
        returns[indices] += gamma**depth * reward
        states[indices] = successors
        alive[indices] = ~terminated
        costs["model_samples"] += count["model_samples"]
        costs["model_forward_calls"] += count["model_forward_calls"]
    return returns.reshape(candidates, particles).mean(dim=1), costs


def cem_update(mean, variance, elites, *, smoothing: float, minimum_variance):
    """MLE variance uses denominator N; smoothing weights the previous search."""
    elite_mean = elites.mean(dim=0)
    elite_variance = elites.var(dim=0, unbiased=False)
    updated_mean = smoothing * mean + (1 - smoothing) * elite_mean
    updated_variance = smoothing * variance + (1 - smoothing) * elite_variance
    return updated_mean, torch.maximum(
        updated_variance, torch.as_tensor(minimum_variance)
    )
