"""Official AFHQv2 download, original images and deterministic three-class splits."""

import json
import random
import shutil
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath

import requests
from tqdm import tqdm

CLASSES = ("cat", "dog", "wild")
SOURCE_URL = "https://www.dropbox.com/s/vkzjokiwof5h8w6/afhq_v2.zip?dl=1"
SOURCE_IMAGE_COUNT = 15_803
SPLIT_SEED = 42
SPLIT_POLICY = {
    "official_test_directory": "test",
    "validation_fraction": 0.1,
    "validation_rounding": "floor per class",
}


def download_afhqv2(root):
    """Download the official ZIP; retain partial bytes for an explicit rerun."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    destination = root / "afhq_v2.zip"
    if destination.is_file():
        if not zipfile.is_zipfile(destination):
            raise ValueError(f"Invalid AFHQv2 archive: {destination}")
        return destination
    partial = destination.with_suffix(".zip.part")
    offset = partial.stat().st_size if partial.exists() else 0
    headers = {"Range": f"bytes={offset}-"} if offset else {}
    with requests.get(
        SOURCE_URL, headers=headers, stream=True, timeout=(10, 60)
    ) as response:
        response.raise_for_status()
        if response.status_code == 206:
            if not response.headers.get("Content-Range", "").startswith(
                f"bytes {offset}-"
            ):
                raise ValueError("Unexpected AFHQv2 download byte range.")
        else:
            offset = 0
        length = response.headers.get("Content-Length")
        total = offset + int(length) if length else None
        with (
            partial.open("ab" if offset else "wb") as stream,
            tqdm(
                total=total,
                initial=offset,
                unit="B",
                unit_scale=True,
                desc="Downloading AFHQv2",
                mininterval=5,
            ) as progress,
        ):
            for chunk in response.iter_content(1024 * 1024):
                if chunk:
                    stream.write(chunk)
                    progress.update(len(chunk))
    if not zipfile.is_zipfile(partial):
        raise ValueError(f"Downloaded file is not an AFHQv2 ZIP: {partial}")
    partial.replace(destination)
    return destination


def extract_afhqv2(archive_path, root):
    """Extract only image members, checking ZIP CRCs and keeping official IDs."""
    root = Path(root)
    with zipfile.ZipFile(archive_path) as archive:
        members = {}
        for info in archive.infolist():
            parts = PurePosixPath(info.filename).parts
            if info.is_dir() or "__MACOSX" in parts:
                continue
            if PurePosixPath(info.filename).suffix.lower() != ".png":
                continue
            if (
                len(parts) < 3
                or parts[-3] not in ("train", "test")
                or parts[-2] not in CLASSES
                or ".." in parts
            ):
                raise ValueError(f"Unexpected AFHQv2 image member: {info.filename}")
            sample = PurePosixPath(*parts[-3:]).as_posix()
            if sample in members:
                raise ValueError(f"Duplicate AFHQv2 image ID: {sample}")
            members[sample] = info
        if len(members) != SOURCE_IMAGE_COUNT:
            raise ValueError(
                f"Expected {SOURCE_IMAGE_COUNT} AFHQv2 images, got {len(members)}."
            )
        for sample, info in tqdm(
            sorted(members.items()),
            desc="Extracting AFHQv2",
            unit="image",
            mininterval=5,
        ):
            destination = root / "images" / sample
            if destination.is_file() and destination.stat().st_size == info.file_size:
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = destination.with_suffix(".tmp")
            try:
                with archive.open(info) as source, temporary.open("wb") as target:
                    shutil.copyfileobj(source, target)
                temporary.replace(destination)
            finally:
                temporary.unlink(missing_ok=True)


def prepare_afhqv2(root, *, download=False):
    """Keep official test IDs; reserve 10% of each training class for validation."""
    root = Path(root)
    if download:
        extract_afhqv2(download_afhqv2(root), root)
    source = root / "images"
    records = sorted(source.glob("*/*/*.png"))
    if len(records) != SOURCE_IMAGE_COUNT:
        raise ValueError(
            f"Expected {SOURCE_IMAGE_COUNT} original AFHQv2 PNGs under {source}; "
            f"found {len(records)}. Use --download to fetch or repair the source."
        )
    grouped = {(split, name): [] for split in ("train", "test") for name in CLASSES}
    for path in records:
        split, name, _ = path.relative_to(source).parts
        if (split, name) not in grouped:
            raise ValueError(f"Unexpected AFHQv2 source image: {path}")
        grouped[split, name].append(path.relative_to(source).as_posix())
    splits = {name: [] for name in ("train", "validation", "test")}
    rng = random.Random(SPLIT_SEED)
    for label, name in enumerate(CLASSES):
        train, test = grouped["train", name], grouped["test", name]
        validation_count = int(len(train) * SPLIT_POLICY["validation_fraction"])
        if not validation_count or not test:
            raise ValueError(f"Missing AFHQv2 training or test examples for {name}.")
        rng.shuffle(train)
        for split, selected in (
            ("train", sorted(train[validation_count:])),
            ("validation", sorted(train[:validation_count])),
            ("test", test),
        ):
            splits[split].extend([[sample, label] for sample in selected])
    manifest = {
        "dataset": "AFHQv2",
        "source_url": SOURCE_URL,
        "split_seed": SPLIT_SEED,
        "split_policy": SPLIT_POLICY,
        "classes": list(CLASSES),
        "source_counts": {
            split: {name: len(grouped[split, name]) for name in CLASSES}
            for split in ("train", "test")
        },
        "splits": splits,
        "split_class_counts": {
            split: dict(sorted(Counter(label for _, label in rows).items()))
            for split, rows in splits.items()
        },
    }
    destination = root / "diffusion_manifest.json"
    serialized = json.dumps(manifest, indent=2) + "\n"
    if destination.exists() and json.loads(destination.read_text()) != json.loads(
        serialized
    ):
        raise ValueError(
            "Existing AFHQv2 manifest differs; use a separate data directory."
        )
    temporary = destination.with_suffix(".tmp")
    temporary.write_text(serialized)
    temporary.replace(destination)
    return destination
