"""Paths, reproducible initialization and image export for the lessons."""

import torch
from torchvision.utils import save_image

from dl_utils.filesystem.project_root import infer_project_root

PROJECT_ROOT = infer_project_root()
DATA_DIR = PROJECT_ROOT / "data/afhqv2-128"
OUTPUT_ROOT = PROJECT_ROOT / "output/diffusion"


def setup(output_dir):
    torch.manual_seed(42)
    output_dir.mkdir(parents=True, exist_ok=True)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def preview(path, images, nrow=8):
    save_image(images.detach().float().cpu().add(1).div(2).clamp(0, 1), path, nrow=nrow)
