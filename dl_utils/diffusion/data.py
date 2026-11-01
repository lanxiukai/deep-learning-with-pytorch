"""Read the shared AFHQv2 PNG cache and derive aligned 64px observations."""

import json
from itertools import zip_longest
from pathlib import Path
from typing import cast

import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from dl_utils.data.datasets.afhq import CACHE_SPEC, CLASSES
from dl_utils.filesystem.project_root import infer_project_root

DATA_DIR = infer_project_root() / "data/afhqv2-128"
NUM_CLASSES = len(CLASSES)


def evaluation_data_root(state, override=None):
    """Use an explicit evaluation path or the dataset recorded during training."""
    return (
        override
        if override is not None
        else state.get("data_config", {}).get("root", DATA_DIR)
    )


def prepared_manifest(root):
    path = Path(root) / "diffusion_manifest.json"
    if not path.is_file():
        raise FileNotFoundError(
            f"Prepared AFHQv2 manifest not found: {path}. "
            "Run tool_scripts/download_dataset.py --dataset afhqv2 first."
        )
    manifest = json.loads(path.read_text())
    if manifest.get("cache") != CACHE_SPEC:
        raise ValueError("Expected the prepared AFHQv2 128px PNG cache.")
    return manifest


class AFHQImages(Dataset):
    def __init__(self, root, split="train", image_size=128, augment=False, limit=None):
        self.root, self.image_size = Path(root), image_size
        manifest = prepared_manifest(root)
        self.classes = manifest["classes"]
        self.records = manifest["splits"][split]
        if limit is not None:
            groups = [
                [r for r in self.records if r[1] == c] for c in range(NUM_CLASSES)
            ]
            self.records = [
                r for row in zip_longest(*groups) for r in row if r is not None
            ][:limit]
        operations = [transforms.RandomHorizontalFlip()] if augment else []
        self.transform = transforms.Compose(
            operations + [transforms.ToTensor(), transforms.Normalize(0.5, 0.5)]
        )

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        sample, label = self.records[index]
        with Image.open(
            self.root / "images" / Path(sample).with_suffix(".png")
        ) as image:
            if image.size != (128, 128) or image.mode != "RGB":
                raise ValueError("Expected a prepared 128x128 RGB image.")
            tensor = cast(torch.Tensor, self.transform(image))
        if self.image_size == 64:
            tensor = low_resolution(tensor.unsqueeze(0)).squeeze(0)
        return tensor, label


def make_loader(
    root=DATA_DIR,
    split="train",
    *,
    image_size=128,
    batch_size=16,
    num_workers=4,
    augment=None,
    shuffle=None,
    limit=None,
):
    training = split == "train"
    dataset = AFHQImages(
        root, split, image_size, training if augment is None else augment, limit
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=training if shuffle is None else shuffle,
        pin_memory=torch.cuda.is_available(),
    )


def data_config(root=DATA_DIR, image_size=128, augment=True):
    manifest = prepared_manifest(root)
    return {
        "dataset": "AFHQv2",
        "root": str(Path(root).resolve()),
        "classes": manifest["classes"],
        "split_seed": manifest["split_seed"],
        "split_policy": manifest["split_policy"],
        "image_size": image_size,
        "preprocessing": {
            "cache": dict(manifest["cache"]),
            "training_augmentation": "horizontal flip" if augment else "none",
            "input_64px": "antialiased bicubic tensor downsample from the 128px cache",
        },
        "range": [-1, 1],
        "split_sizes": {k: len(v) for k, v in manifest["splits"].items()},
    }


def low_resolution(images):
    return F.interpolate(
        images, scale_factor=0.5, mode="bicubic", align_corners=False, antialias=True
    )


def upsample(low, size):
    return F.interpolate(
        low, size=size, mode="bicubic", align_corners=False, antialias=True
    )
