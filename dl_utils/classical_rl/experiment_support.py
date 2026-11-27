"""Independent RNG streams for classical reinforcement-learning experiments."""

import numpy as np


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
