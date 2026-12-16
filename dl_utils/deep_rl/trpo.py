"""Trust region policy optimization for categorical policies."""

import torch
from torch.nn.utils import parameters_to_vector


def _conjugate_gradient(matvec, rhs, steps):
    """Approximately solve a positive definite system using matrix products."""
    tolerance_squared = 1e-12
    solution = torch.zeros_like(rhs)
    residual = direction = rhs
    residual_squared = residual.dot(residual)
    if not tolerance_squared < residual_squared < torch.inf:
        return None

    for _ in range(steps):
        product = matvec(direction)
        curvature = direction.dot(product)
        if not 0 < curvature < torch.inf:
            return None
        step = residual_squared / curvature
        solution = solution + step * direction
        residual = residual - step * product
        next_residual_squared = residual.dot(residual)
        if not torch.isfinite(next_residual_squared):
            return None
        if next_residual_squared <= tolerance_squared:
            break
        direction = residual + (next_residual_squared / residual_squared) * direction
        residual_squared = next_residual_squared
    return solution


def update_trpo_policy(
    actor,
    observations,
    actions,
    old_log_prob,
    advantages,
    *,
    max_kl=0.01,
    damping=0.1,
    cg_steps=10,
    backtrack_steps=10,
) -> float | None:
    """Return the realized mean KL of an accepted update, or None on rejection.

    Call with the actor that sampled the fresh rollout so its current logits
    give the old distribution for all actions.
    """
    expected = (len(observations),)
    if any(x.shape != expected for x in (actions, old_log_prob, advantages)):
        raise ValueError(
            "Expected one action, old log probability and advantage per observation."
        )
    parameters = tuple(
        parameter for parameter in actor.parameters() if parameter.requires_grad
    )
    if not parameters:
        return None

    log_probs = actor(observations).log_softmax(dim=-1)
    old_log_probs = log_probs.detach()
    old_probs = old_log_probs.exp()
    old_log_prob = old_log_prob.detach()
    advantages = advantages.detach()

    def surrogate(log_probs):
        sampled = log_probs.gather(-1, actions[:, None]).squeeze(-1)
        ratio = (sampled - old_log_prob).exp()
        return (ratio * advantages).mean()

    def mean_kl(log_probs):
        return (old_probs * (old_log_probs - log_probs)).sum(dim=-1).mean()

    old_surrogate = surrogate(log_probs)
    gradient = parameters_to_vector(
        torch.autograd.grad(old_surrogate, parameters, retain_graph=True)
    )
    kl_gradient = parameters_to_vector(
        torch.autograd.grad(mean_kl(log_probs), parameters, create_graph=True)
    )

    def damped_fisher_product(vector):
        # At the sampling policy the Hessian of mean KL is the Fisher matrix.
        product = torch.autograd.grad(
            kl_gradient.dot(vector), parameters, retain_graph=True
        )
        return parameters_to_vector(product) + damping * vector

    direction = _conjugate_gradient(damped_fisher_product, gradient, cg_steps)
    if direction is None:
        return None
    curvature = direction.dot(damped_fisher_product(direction))
    slope = gradient.dot(direction)
    if not (0 < curvature < torch.inf and 0 < slope < torch.inf):
        return None
    step = direction * (2 * max_kl / curvature).sqrt()

    with torch.no_grad():
        old_parameters = parameters_to_vector(parameters)
        sizes = [parameter.numel() for parameter in parameters]

        def copy_parameters(vector):
            for parameter, part in zip(parameters, vector.split(sizes), strict=True):
                parameter.copy_(part.view_as(parameter))

        accepted = False
        try:
            for attempt in range(backtrack_steps):
                candidate = old_parameters + 0.5**attempt * step
                if not torch.isfinite(candidate).all():
                    continue
                copy_parameters(candidate)
                candidate_log_probs = actor(observations).log_softmax(dim=-1)
                gain = surrogate(candidate_log_probs) - old_surrogate
                kl = mean_kl(candidate_log_probs)
                if 0 < gain < torch.inf and torch.isfinite(kl) and kl <= max_kl:
                    accepted = True
                    return max(kl.item(), 0.0)
        finally:
            if not accepted:
                copy_parameters(old_parameters)
    return None
