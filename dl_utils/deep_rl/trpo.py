"""Trust region policy optimization for categorical policies."""

import torch
from torch.nn.utils import parameters_to_vector


def _conjugate_gradient(matvec, rhs, steps):
    """Approximately solve a positive definite system using matrix products."""
    # Solve M @ solution = rhs with vectors of shape (P,). matvec computes M @ v.
    tolerance_squared = 1e-12
    solution = torch.zeros_like(rhs)
    # At the zero solution, the residual rhs - M @ solution equals rhs.
    residual = direction = rhs
    residual_squared = residual.dot(residual)
    if not tolerance_squared < residual_squared < torch.inf:
        return None

    for _ in range(steps):
        product = matvec(direction)
        curvature = direction.dot(product)
        if not 0 < curvature < torch.inf:
            return None
        # Take a CG step and reuse M @ direction to update the residual.
        alpha = residual_squared / curvature
        solution = solution + alpha * direction
        residual = residual - alpha * product
        next_residual_squared = residual.dot(residual)
        if not torch.isfinite(next_residual_squared):
            return None
        if next_residual_squared <= tolerance_squared:
            break
        # Mix the residual with the prior direction to keep the directions conjugate.
        beta = next_residual_squared / residual_squared
        direction = residual + beta * direction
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
    backtrack_factor=0.5,
) -> float | None:
    """Return the realized mean KL of an accepted update, or None on rejection.

    Call with the actor that sampled the fresh rollout so its current logits
    give the old distribution for all actions.
    """
    # For T rollout steps, observations are (T, D) and actions, sampled old log
    # probabilities, and advantages are each (T,).
    parameters = tuple(
        parameter for parameter in actor.parameters() if parameter.requires_grad
    )
    if not parameters:
        return None

    # Convert logits to differentiable log probabilities (T, A) over A actions.
    log_probs = actor(observations).log_softmax(dim=-1)
    # Freeze the full sampling distribution (T, A) as the old-policy KL reference.
    old_log_probs = log_probs.detach()
    old_probs = old_log_probs.exp()
    # The rollout log probabilities (T,) cover the sampled action at each step.
    # Each old_log_prob[t] corresponds to old_log_probs[t, actions[t]].
    # Detach them and the (T,) advantages to fix the inputs to the surrogate.
    old_log_prob = old_log_prob.detach()
    advantages = advantages.detach()

    def surrogate(log_probs):
        # Gather the (T,) log probabilities of the sampled actions and form
        # the new-to-old probability ratio that weights each advantage.
        sampled = log_probs.gather(-1, actions[:, None]).squeeze(-1)
        ratio = (sampled - old_log_prob).exp()
        return (ratio * advantages).mean()

    def mean_kl(log_probs):
        # Sum KL(old || candidate) over actions, then average over observations.
        return (old_probs * (old_log_probs - log_probs)).sum(dim=-1).mean()

    # Flatten the surrogate and KL derivatives to (P,), one entry per scalar
    # parameter. Keep the KL derivative graph for Hessian-vector products.
    old_surrogate = surrogate(log_probs)
    gradient = parameters_to_vector(
        torch.autograd.grad(old_surrogate, parameters, retain_graph=True)
    )
    kl_gradient = parameters_to_vector(
        torch.autograd.grad(mean_kl(log_probs), parameters, create_graph=True)
    )

    def damped_fisher_product(vector):
        # At the sampling policy the Hessian of mean KL is the Fisher matrix.
        # Differentiate the dot product to compute F @ vector, then add damping.
        product = torch.autograd.grad(
            kl_gradient.dot(vector), parameters, retain_graph=True
        )
        return parameters_to_vector(product) + damping * vector

    # Solve (F + damping * I) @ direction = gradient for the ascent direction.
    direction = _conjugate_gradient(damped_fisher_product, gradient, cg_steps)
    if direction is None:
        return None
    curvature = direction.dot(damped_fisher_product(direction))
    slope = gradient.dot(direction)
    if not (0 < curvature < torch.inf and 0 < slope < torch.inf):
        return None
    # Scale the step so its damped quadratic KL estimate equals max_kl.
    step = direction * (2 * max_kl / curvature).sqrt()

    with torch.no_grad():
        # Save the flat (P,) vector before temporarily installing candidates.
        old_parameters = parameters_to_vector(parameters)
        sizes = [parameter.numel() for parameter in parameters]

        def copy_parameters(vector):
            # Split the vector in parameter order and restore each tensor shape.
            for parameter, part in zip(parameters, vector.split(sizes), strict=True):
                parameter.copy_(part.view_as(parameter))

        accepted = False
        try:
            # Try the full step first, then shrink it after each rejection.
            for attempt in range(backtrack_steps):
                candidate = old_parameters + backtrack_factor**attempt * step
                if not torch.isfinite(candidate).all():
                    continue
                copy_parameters(candidate)
                candidate_log_probs = actor(observations).log_softmax(dim=-1)
                gain = surrogate(candidate_log_probs) - old_surrogate
                kl = mean_kl(candidate_log_probs)
                # Keep only a finite improvement within the measured KL limit.
                if 0 < gain < torch.inf and torch.isfinite(kl) and kl <= max_kl:
                    accepted = True
                    return max(kl.item(), 0.0)
        finally:
            # Roll back the temporary parameters whenever no candidate was accepted.
            if not accepted:
                copy_parameters(old_parameters)
    return None
