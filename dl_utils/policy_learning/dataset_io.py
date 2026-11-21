"""Read and write frozen offline datasets and their metadata."""

import json
from pathlib import Path

import numpy as np

from dl_utils.policy_learning.datasets import FrozenDataset


def save_dataset(directory: Path, arrays: dict, metadata: dict) -> None:
    """Create a frozen dataset directory; never replace an existing dataset."""
    directory.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(directory / "dataset.npz", allow_pickle=False, **arrays)
    (directory / "metadata.json").write_text(
        json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def load_dataset(directory: Path) -> FrozenDataset:
    with np.load(directory / "dataset.npz", allow_pickle=False) as source:
        arrays = {name: np.array(source[name], copy=True) for name in source.files}
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    for array in arrays.values():
        array.setflags(write=False)
    return FrozenDataset(arrays, metadata)
