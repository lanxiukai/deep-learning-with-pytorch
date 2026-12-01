"""Shared checkpoint I/O and independent policy evaluation."""

import numpy as np
import torch

from dl_utils.training.checkpoints import (
    atomic_torch_save,
    load_training_checkpoint,
    make_training_checkpoint,
)


def _checkpoint_metadata(boundary):
    return {
        "boundary": boundary,
        "environment_state_saved": False,
        "resume_semantics": "Reset a new explicitly seeded episode; no arbitrary-step environment continuation.",
    }


def save_checkpoint(
    path, *, models, optimizers, counters, boundary, rngs=None, replay=None, extra=None
):
    """Save training state at an explicit episode or update boundary."""
    training_state = {
        "counters": dict(counters),
        "rngs": {name: rng.bit_generator.state for name, rng in (rngs or {}).items()},
        "replay": None if replay is None else replay.state_dict(),
        "extra": extra or {},
    }
    payload = make_training_checkpoint(
        epoch=max(1, counters.get("updates", counters.get("episodes", 1))),
        models=models,
        optimizers=optimizers,
        training_state=training_state,
        metadata=_checkpoint_metadata(boundary),
    )
    return atomic_torch_save(payload, path)


def load_checkpoint(path, *, models, optimizers, boundary, rngs=None, replay=None):
    """Restore models, optimizers, counters, and optional sampling state."""
    checkpoint = load_training_checkpoint(
        path,
        models=models,
        optimizers=optimizers,
        expected_metadata=_checkpoint_metadata(boundary),
    )
    state = checkpoint["training_state"]
    for name, rng in (rngs or {}).items():
        rng.bit_generator.state = state["rngs"][name]
    if replay is not None:
        replay.load_state_dict(state["replay"])
    return state


def greedy_discrete(model):
    """Return a greedy action rule for a discrete model in evaluation mode."""
    model.eval()

    @torch.no_grad()
    def action(observation):
        # D = observation_dim, A = num_actions.
        # observation (D,) -> model input (1, D) -> action scores (1, A).
        # Argmax over actions gives an index (1,), extracted as a Python int.
        return int(model(torch.as_tensor(observation)[None]).argmax(dim=-1).item())

    return action


@torch.no_grad()
def evaluate_policy(env_factory, action_fn, seeds, *, gamma=1.0):
    """Evaluate complete seeded episodes in independent environments."""
    records = {
        name: []
        for name in (
            "returns",
            "discounted_returns",
            "lengths",
            "terminated",
            "truncated",
        )
    }
    for seed in seeds:
        env = env_factory()
        observation = env.reset(int(seed))
        total, discounted, length = 0.0, 0.0, 0
        while True:
            action = action_fn(observation)
            observation, reward, terminated, truncated, _ = env.step(action)
            total += reward
            discounted += gamma**length * reward
            length += 1
            if terminated or truncated:
                break
        for name, value in zip(
            records, (total, discounted, length, terminated, truncated)
        ):
            records[name].append(value)
    return {name: np.asarray(values) for name, values in records.items()}
