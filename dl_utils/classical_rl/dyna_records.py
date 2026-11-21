"""Save Dyna run arrays and the learned transition table."""

from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from dl_utils.classical_rl.planning import DeterministicModel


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
