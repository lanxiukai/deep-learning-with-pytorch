"""Complete Dreamer save/load at declared episode and optimizer boundaries."""

from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch


def save_checkpoint(
    path: Path,
    model,
    optimizer,
    replay,
    counters,
    generators,
    numpy_generators,
    *,
    at_episode_boundary: bool,
    history=(),
):
    if not at_episode_boundary:
        raise ValueError(
            "Environment state is not saved; checkpoints require a completed episode and update boundary."
        )
    payload = {
        "schema": 1,
        "boundary": "Between complete episodes and complete optimizer updates",
        "config": asdict(model.config),
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "replay": replay.state_dict(),
        "counters": counters,
        "history": list(history),
        "torch_rng": torch.get_rng_state(),
        "numpy_global_rng": np.random.get_state(),
        "generators": {
            name: generator.get_state() for name, generator in generators.items()
        },
        "numpy_generators": {
            name: generator.bit_generator.state
            for name, generator in numpy_generators.items()
        },
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def load_checkpoint(path: Path, model, optimizer, replay, generators, numpy_generators):
    # These are locally generated training checkpoints, including replay arrays.
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload["schema"] != 1 or payload["config"] != asdict(model.config):
        raise ValueError(
            "Checkpoint schema and selected model configuration must match."
        )
    if (
        payload["generators"].keys() != generators.keys()
        or payload["numpy_generators"].keys() != numpy_generators.keys()
    ):
        raise ValueError(
            "All saved RNG streams must be supplied for boundary recovery."
        )
    model.load_state_dict(payload["model"])
    optimizer.load_state_dict(payload["optimizer"])
    replay.load_state_dict(payload["replay"])
    for name, generator in generators.items():
        generator.set_state(payload["generators"][name])
    for name, generator in numpy_generators.items():
        generator.bit_generator.state = payload["numpy_generators"][name]
    torch.set_rng_state(payload["torch_rng"])
    np.random.set_state(payload["numpy_global_rng"])
    return payload["counters"], payload["history"]
