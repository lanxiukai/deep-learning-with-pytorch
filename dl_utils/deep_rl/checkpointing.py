"""Reuse repository checkpoint I/O at explicit RL episode/update boundaries."""

from dl_utils.training.checkpoints import (
    atomic_torch_save,
    load_training_checkpoint,
    make_training_checkpoint,
)


def save_checkpoint(
    path, *, models, optimizers, counters, boundary, rngs=None, replay=None, extra=None
):
    if boundary not in ("episode", "update"):
        raise ValueError("Declare an episode or update boundary.")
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
        metadata={
            "boundary": boundary,
            "environment_state_saved": False,
            "resume_semantics": "Reset a new explicitly seeded episode; no arbitrary-step environment continuation.",
        },
    )
    return atomic_torch_save(payload, path)


def load_checkpoint(path, *, models, optimizers, boundary, rngs=None, replay=None):
    checkpoint = load_training_checkpoint(
        path,
        models=models,
        optimizers=optimizers,
        expected_metadata={
            "boundary": boundary,
            "environment_state_saved": False,
            "resume_semantics": "Reset a new explicitly seeded episode; no arbitrary-step environment continuation.",
        },
    )
    state = checkpoint["training_state"]
    if set(state["rngs"]) != set(rngs or {}):
        raise ValueError("The saved and supplied local RNG names must match.")
    for name, rng in (rngs or {}).items():
        rng.bit_generator.state = state["rngs"][name]
    if replay is not None:
        if state["replay"] is None:
            raise ValueError("The checkpoint does not contain replay.")
        replay.load_state_dict(state["replay"])
    return state
