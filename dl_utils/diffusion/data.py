"""Shared AFHQv2-128 cache, official test images and fixed training/validation IDs."""

import json
from itertools import zip_longest
from pathlib import Path

import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from dl_utils.data.datasets.afhq import CLASSES, SPLIT_POLICY, SPLIT_SEED

NUM_CLASSES = len(CLASSES)
CACHE_SPEC = {
    "version": 1,
    "image_size": 128,
    "mode": "RGB",
    "format": "PNG",
    "geometry": "bicubic short-edge resize; center crop",
    "minimum_source_short_edge": 128,
}


def prepared_manifest(root):
    path = Path(root) / "diffusion_manifest.json"
    if not path.is_file():
        raise FileNotFoundError(
            f"Prepared AFHQv2 manifest not found: {path}. Run "
            "tool_scripts/download_dataset.py --dataset afhqv2 first."
        )
    manifest = json.loads(path.read_text())
    if (
        manifest.get("dataset") != "AFHQv2"
        or manifest.get("classes") != list(CLASSES)
        or manifest.get("split_seed") != SPLIT_SEED
        or manifest.get("split_policy") != SPLIT_POLICY
        or manifest.get("cache") != CACHE_SPEC
    ):
        raise ValueError(
            "Expected the prepared AFHQv2 128px PNG cache. Run "
            "tool_scripts/download_dataset.py --dataset afhqv2 and point "
            "--data-dir to data/afhqv2-128, not the original archive directory."
        )
    return manifest


class AFHQImages(Dataset):
    def __init__(self, root, split="train", image_size=128, augment=False, limit=None):
        self.root = Path(root)
        if image_size not in (64, 128):
            raise ValueError("Expected 128px images or derived 64px observations.")
        self.image_size = image_size
        manifest = prepared_manifest(self.root)
        self.classes = manifest["classes"]
        self.records = manifest["splits"][split]
        if limit is not None:
            if limit < 1:
                raise ValueError("The image limit must be positive.")
            groups = [
                [r for r in self.records if r[1] == c] for c in range(NUM_CLASSES)
            ]
            self.records = [
                r for row in zip_longest(*groups) for r in row if r is not None
            ][:limit]
        operations = []
        if augment:
            operations.append(transforms.RandomHorizontalFlip())
        self.transform = transforms.Compose(
            operations + [transforms.ToTensor(), transforms.Normalize(0.5, 0.5)]
        )

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        sample, label = self.records[index]
        path = self.root / "images" / Path(sample).with_suffix(".png")
        with Image.open(path) as image:
            if image.size != (128, 128) or image.mode != "RGB":
                raise ValueError(f"Expected a prepared 128x128 RGB image: {path}")
            tensor = self.transform(image)
        if self.image_size == 64:
            tensor = low_resolution(tensor.unsqueeze(0)).squeeze(0)
        return tensor, label


def make_loader(args, split="train", *, augment=None, shuffle=None, limit=None):
    training = split == "train"
    dataset = AFHQImages(
        args.data_dir,
        split,
        args.image_size,
        training if augment is None else augment,
        limit,
    )
    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=training if shuffle is None else shuffle,
        num_workers=args.num_workers,
        pin_memory=args.device != "cpu",
    )


def data_config(args):
    manifest = prepared_manifest(args.data_dir)
    return {
        "dataset": "AFHQv2",
        "classes": manifest["classes"],
        "split_seed": manifest["split_seed"],
        "split_policy": dict(manifest["split_policy"]),
        "image_size": args.image_size,
        "preprocessing": {
            "cache": dict(manifest["cache"]),
            "training_augmentation": "horizontal flip",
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
