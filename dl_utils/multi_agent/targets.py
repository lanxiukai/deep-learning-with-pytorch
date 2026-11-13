"""Legal local target maxima, evaluated only on live, nonpadding transitions."""

import numpy as np
import torch


@torch.no_grad()
def target_utilities(target_agents, next_observations, next_legal, live):
    result = torch.zeros_like(next_observations[..., 0])
    if live.any():
        legal = next_legal[live]
        if not legal.any(dim=-1).all():
            raise ValueError(
                "Every nonterminal active agent needs a legal successor action."
            )
        values = target_agents(next_observations[live])
        result[live] = values.masked_fill(~legal, -torch.inf).max(dim=-1).values
    return result


@torch.no_grad()
def decentralized_actions(agents, local_observations, legal, *, epsilon, rng):
    """Execution API deliberately has no global state, mixer or target argument."""
    values = agents(torch.as_tensor(local_observations)[None])[0].numpy()
    actions = []
    for scores, allowed in zip(values, legal, strict=True):
        candidates = np.flatnonzero(allowed)
        if len(candidates) == 0:
            raise ValueError("Action selection requires an active local legal set.")
        if rng.random() < epsilon:
            actions.append(int(rng.choice(candidates)))
        else:
            tied = candidates[scores[candidates] == scores[candidates].max()]
            actions.append(int(rng.choice(tied)))
    return np.array(actions, dtype=np.int64)
