"""Actor and optional value updates for a batch of discounted return targets."""

import numpy as np
import torch


def update_policy_gradient(
    actor,
    value,
    optimizers,
    states,
    actions,
    targets,
    *,
    gamma,
    start_time,
    reduce_loss,
    value_fit_steps,
):
    """Weight sampled log probabilities with advantages from the pre-update critic."""
    batch = torch.as_tensor(np.asarray(states))
    target = torch.as_tensor(targets, dtype=torch.float32)
    with torch.no_grad():
        advantage = target if value is None else target - value(batch).squeeze(-1)
    log_prob = actor.distribution(batch).log_prob(torch.as_tensor(actions))
    times = torch.arange(start_time, start_time + len(actions))
    actor_loss = reduce_loss(-(gamma**times) * advantage * log_prob)
    optimizers["actor"].zero_grad()
    actor_loss.backward()
    torch.nn.utils.clip_grad_norm_(actor.parameters(), 5.0)
    optimizers["actor"].step()

    value_losses = []
    if value is not None:
        for _ in range(value_fit_steps):
            loss = 0.5 * (value(batch).squeeze(-1) - target).square().mean()
            optimizers["value"].zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(value.parameters(), 5.0)
            optimizers["value"].step()
            value_losses.append(loss.detach().item())
    return actor_loss.detach().item(), value_losses
