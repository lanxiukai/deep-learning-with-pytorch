"""Independent RNG streams for classical reinforcement-learning experiments."""

import numpy as np


def make_rngs(
    seed: int, run_index: int, algorithm_id: int
) -> tuple[np.random.Generator, np.random.Generator]:
    """Construct action and transition substreams for one run.

    Stable algorithm IDs make the streams independent of run order.
    """
    run_seed = np.random.SeedSequence(seed, spawn_key=(run_index, algorithm_id))
    action_seed, transition_seed = run_seed.spawn(2)
    return (
        np.random.Generator(np.random.PCG64(action_seed)),
        np.random.Generator(np.random.PCG64(transition_seed)),
    )
