"""Independent experiment RNG streams and Dyna run archives."""

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from dl_utils.classical_rl.dyna_model import DeterministicModel


def make_rngs(
    seed: int, run_index: int, algorithm_id: int
) -> tuple[np.random.Generator, np.random.Generator, dict]:
    """Construct action/reward substreams without changing any global RNG.

    The caller assigns stable algorithm IDs. Stream IDs are actions=0 and
    rewards=1; adding runs or changing iteration order leaves existing keys alone.
    """
    generators = []
    streams = {}
    for stream_id, purpose in enumerate(("actions", "rewards")):
        sequence = np.random.SeedSequence(
            entropy=seed,
            spawn_key=(run_index, algorithm_id, stream_id),
            pool_size=4,
        )
        generators.append(np.random.Generator(np.random.PCG64(sequence)))
        streams[purpose] = {
            "bit_generator": "PCG64",
            "seed_sequence": sequence.state,
        }
    return generators[0], generators[1], streams


def save_dyna_run(
    path: Path, arrays: dict[str, NDArray], model: DeterministicModel
) -> None:
    np.savez_compressed(
        path,
        allow_pickle=False,
        **arrays,
        next_states=model.next_states,
        model_rewards=model.rewards,
        model_terminated=model.terminated,
        last_tried=model.last_tried,
        real_observed=model.real_observed,
    )
